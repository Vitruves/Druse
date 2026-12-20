// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import MetalKit

// MARK: - LigandMini3DView
//
// Self-contained 3D viewport with isolated state. This struct exists to keep
// the embedded MetalView shielded from the database window's state churn —
// when the parent window has many @State / @Observable properties (db.entries,
// conformers, ligand2DImage, inspectedEntry, ...), repeated re-evaluation of
// the parent's body can starve a deeply-nested MetalMTKView's display link
// and make 3D rotation feel multi-second-laggy.
//
// By packaging the renderer + MetalView + conformer navigation into a separate
// View struct with its own @State, the only re-evaluation triggers for this
// view are: a new ligand passed in (atoms changed), or a conformer switch.
// Everything else in the database window is invisible to this struct.

struct LigandMini3DView: View {
    var entryID: UUID? = nil
    let atoms: [Atom]
    let bonds: [Bond]
    let conformers: [LigandDatabaseWindow.ConformerEntry]
    @Binding var selectedConformerIndex: Int
    /// A preparation is running (the empty state shows progress instead of its button).
    var isPreparing: Bool = false
    /// Prepares the compound from the empty state; nil hides the button.
    var onPrepare: (() -> Void)? = nil

    @Environment(\.colorScheme) private var colorScheme
    @State private var renderer: Renderer?

    /// Structure identity key covering entry ID, atom/bond counts, and endpoint coordinates
    /// so switching between constitutional/stereo isomers always refreshes the 3D scene.
    private var structureIdentity: Int {
        var hasher = Hasher()
        hasher.combine(entryID)
        hasher.combine(atoms.count)
        hasher.combine(bonds.count)
        if let first = atoms.first {
            hasher.combine(first.element.rawValue)
            hasher.combine(Int((first.position.x * 1000).rounded()))
            hasher.combine(Int((first.position.y * 1000).rounded()))
            hasher.combine(Int((first.position.z * 1000).rounded()))
        }
        if let last = atoms.last {
            hasher.combine(last.element.rawValue)
            hasher.combine(Int((last.position.x * 1000).rounded()))
            hasher.combine(Int((last.position.y * 1000).rounded()))
            hasher.combine(Int((last.position.z * 1000).rounded()))
        }
        return hasher.finalize()
    }

    var body: some View {
        VStack(spacing: 0) {
            if let renderer = renderer {
                MetalView(renderer: renderer)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if atoms.isEmpty {
                VStack(spacing: DS.Space.m) {
                    Image(systemName: "cube.transparent")
                        .font(.title2)
                        .symbolRenderingMode(.hierarchical)
                        .foregroundStyle(.tertiary)
                    Text(isPreparing ? "Preparing…" : "No 3D structure yet")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                    if isPreparing {
                        ProgressView().controlSize(.small)
                    } else if let onPrepare {
                        Button(action: onPrepare) {
                            Label("Prepare", systemImage: "wand.and.stars")
                        }
                        .controlSize(.small)
                        .help("Generate 3D coordinates, charges and conformers for this compound")
                    }
                }
                .padding(DS.Space.l)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(DS.Color.cardFill)
            } else {
                Color.clear
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .onAppear { initRenderer() }
            }

            // Integrated clickable conformer energy strip
            if !conformers.isEmpty {
                Divider()
                conformerEnergyStrip
            }
        }
        .onChange(of: colorScheme) { _, scheme in
            renderer?.themeMode = scheme == .light ? 1 : 0
        }
        .onChange(of: structureIdentity) { _, _ in
            if atoms.isEmpty {
                // Keep Renderer and its compiled Metal pipelines alive; clear only geometry.
                renderer?.updateMoleculeData(atoms: [], bonds: [])
            } else {
                // New molecule or re-prepared coordinates — update and re-fit camera.
                updateRenderer(atoms: atoms, bonds: bonds, fit: true)
            }
        }
        .onChange(of: selectedConformerIndex) { _, newIdx in
            guard newIdx >= 0, newIdx < conformers.count else { return }
            let conf = conformers[newIdx]
            // Geometry-only update — preserve camera angle.
            updateRenderer(atoms: conf.molecule.atoms, bonds: conf.molecule.bonds, fit: false)
        }
    }

    @ViewBuilder
    private var conformerEnergyStrip: some View {
        let clampedIdx = min(max(selectedConformerIndex, 0), max(conformers.count - 1, 0))
        let minEnergy = conformers.map(\.energy).min() ?? 0
        let maxDelta = max(conformers.map { $0.energy - minEnergy }.max() ?? 0, 0.5)
        let activeDelta = clampedIdx < conformers.count ? conformers[clampedIdx].energy - minEnergy : 0

        HStack(spacing: DS.Space.s) {
            HStack(spacing: DS.Space.xxs) {
                Button(action: { stepConformer(by: -1) }) {
                    Image(systemName: "chevron.left")
                        .font(DS.Font.caption.weight(.semibold))
                }
                .buttonStyle(.borderless)
                .disabled(conformers.count <= 1)
                .help("Previous conformer")
                .accessibilityLabel("Previous conformer")

                Text("\(clampedIdx + 1)/\(conformers.count)")
                    .font(DS.Font.monoSmall.weight(.medium))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 28, alignment: .center)

                Button(action: { stepConformer(by: 1) }) {
                    Image(systemName: "chevron.right")
                        .font(DS.Font.caption.weight(.semibold))
                }
                .buttonStyle(.borderless)
                .disabled(conformers.count <= 1)
                .help("Next conformer")
                .accessibilityLabel("Next conformer")
            }

            if conformers.count > 1 {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(alignment: .bottom, spacing: 3) {
                        ForEach(Array(conformers.enumerated()), id: \.offset) { idx, conf in
                            let delta = max(0, conf.energy - minEnergy)
                            let fraction = min(1.0, delta / maxDelta)
                            let barHeight = 5 + CGFloat(fraction) * 11
                            let isSelected = idx == clampedIdx
                            Button {
                                selectedConformerIndex = idx
                            } label: {
                                VStack(spacing: 0) {
                                    Spacer(minLength: 0)
                                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                                        .fill(conformerBarColor(delta: delta, isSelected: isSelected))
                                        .frame(width: conformers.count > 12 ? 6 : 9, height: barHeight)
                                }
                                .frame(height: 18)
                                .padding(.horizontal, 1)
                                .background(
                                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                                        .fill(isSelected ? DS.Color.accentSoft : .clear)
                                )
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .help(delta < 0.05
                                  ? "Conformer \(idx + 1): lowest energy"
                                  : String(format: "Conformer %d: ΔE +%.1f kcal/mol", idx + 1, delta))
                            .accessibilityLabel("Conformer \(idx + 1)")
                            .accessibilityAddTraits(isSelected ? .isSelected : [])
                        }
                    }
                    .padding(.horizontal, DS.Space.xxs)
                }
                .frame(maxWidth: .infinity)
            } else {
                Spacer(minLength: DS.Space.s)
            }

            Text(activeDelta < 0.05 ? "lowest" : String(format: "+%.1f kcal", activeDelta))
                .font(DS.Font.monoSmall.weight(.medium))
                .monospacedDigit()
                .foregroundStyle(activeDelta < 0.05 ? DS.Color.success : activeDelta < 2.5 ? .secondary : DS.Color.warning)
                .lineLimit(1)
                .help(clampedIdx < conformers.count
                      ? String(format: "Force-field energy %.1f kcal/mol (ΔE %.2f kcal/mol vs lowest of %d conformers)",
                               conformers[clampedIdx].energy, activeDelta, conformers.count)
                      : "")
        }
        .padding(.horizontal, DS.Space.s)
        .frame(height: DS.Size.rowHeight + DS.Space.s)
        .background(.bar)
    }

    private func conformerBarColor(delta: Double, isSelected: Bool) -> Color {
        if isSelected { return DS.Color.accent }
        if delta < 0.05 { return DS.Color.success.opacity(0.75) }
        if delta < 2.5 { return Color.secondary.opacity(0.45) }
        return DS.Color.warning.opacity(0.75)
    }

    private func initRenderer() {
        guard renderer == nil, !atoms.isEmpty else { return }
        guard let device = MTLCreateSystemDefaultDevice() else { return }

        // Bootstrap MTKView for pipeline construction. Discarded after init —
        // the real MTKView is created by MetalView.makeNSView and connected
        // via renderer.mtkView weak ref.
        let tempView = MTKView(frame: CGRect(x: 0, y: 0, width: 400, height: 300), device: device)
        tempView.colorPixelFormat = .bgra8Unorm
        tempView.depthStencilPixelFormat = .depth32Float
        tempView.sampleCount = 4

        guard let r = Renderer(mtkView: tempView) else { return }
        r.themeMode = colorScheme == .light ? 1 : 0
        r.updateMoleculeData(atoms: atoms, bonds: bonds)
        r.fitToContent()
        renderer = r
    }

    private func updateRenderer(atoms: [Atom], bonds: [Bond], fit: Bool) {
        guard let r = renderer else {
            initRenderer()
            return
        }
        r.themeMode = colorScheme == .light ? 1 : 0
        r.updateMoleculeData(atoms: atoms, bonds: bonds)
        if fit { r.fitToContent() }
    }

    private func stepConformer(by delta: Int) {
        guard !conformers.isEmpty else { return }
        let n = conformers.count
        selectedConformerIndex = ((selectedConformerIndex + delta) % n + n) % n
    }
}
