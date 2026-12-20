// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Drusio's 3D mascot floating in the main window. Click to open chat, drag to reposition
/// anywhere in the window, or right-click to customise Drusio.
struct AssistantCornerAvatar: View {
    let containerSize: CGSize

    @Environment(AssistantSession.self) private var session
    @Environment(\.openWindow) private var openWindow
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @AppStorage("ui.showDrusioAvatar") private var showDrusioAvatar = true
    @AppStorage("assistant.avatar.hints") private var showsHints = true
    @AppStorage("assistant.avatar.tint") private var tint = AssistantAvatarTint.aquamarine
    @AppStorage("assistant.avatar.active") private var isActive = true
    @AppStorage("assistant.avatar.foldsWhenThinking") private var foldsWhenThinking = false
    @AppStorage("assistant.avatar.chimes") private var chimes = false
    @AppStorage("assistant.avatar.offsetX") private var savedOffsetX: Double = 0
    @AppStorage("assistant.avatar.offsetY") private var savedOffsetY: Double = 0

    @State private var showsChat = false
    @State private var isHovered = false
    @GestureState private var dragTranslation: CGSize?
    /// True for a few seconds after the hint changes, so a new suggestion shows without hovering.
    @State private var hintIsFresh = false
    /// An expression chosen from the context menu, played over the session's own.
    @State private var previewed: AssistantExpression?

    static let size: CGFloat = 88
    private static let hintWidth: CGFloat = 252
    private static let chatSize = CGSize(width: 470, height: 520)
    private static let edgeMargin: CGFloat = 12

    private var expression: AssistantExpression {
        previewed ?? session.expression(lively: isActive, foldsWhenThinking: foldsWhenThinking)
    }

    private var showsHint: Bool {
        if dragTranslation != nil { return false }
        if session.isDownloadingPackages && !showsChat { return true }
        return showsHints && !showsChat && !session.isGenerating && (isHovered || hintIsFresh)
    }

    private var clampedOffset: CGSize {
        clamp(CGSize(
            width: CGFloat(savedOffsetX) + (dragTranslation?.width ?? 0),
            height: CGFloat(savedOffsetY) + (dragTranslation?.height ?? 0)
        ))
    }

    private var center: CGPoint {
        let inset = Self.edgeMargin + Self.size / 2
        return CGPoint(x: containerSize.width - inset + clampedOffset.width,
                       y: containerSize.height - inset + clampedOffset.height)
    }

    private var opensToRight: Bool { center.x < containerSize.width / 2 }

    var body: some View {
        // Only the avatar determines the anchor. Showing or flipping a hint must
        // never move the hover target or animate the drag offset.
        avatarControl
            .overlay {
                if showsHint, let hint = session.hint {
                    let distance = (Self.size + Self.hintWidth) / 2 + DS.Space.s
                    hintBubble(hint)
                        .offset(x: opensToRight ? distance : -distance)
                }
            }
            .position(center)
            .onChange(of: containerSize, initial: true) { _, size in
                guard size.width > 0, size.height > 0 else { return }
                let c = clamp(CGSize(width: savedOffsetX, height: savedOffsetY))
                if abs(c.width - CGFloat(savedOffsetX)) > 1 || abs(c.height - CGFloat(savedOffsetY)) > 1 {
                    savedOffsetX = Double(c.width)
                    savedOffsetY = Double(c.height)
                }
            }
            .task(id: session.hint) {
                hintIsFresh = true
                guard (try? await Task.sleep(for: .seconds(8))) != nil else { return }
                hintIsFresh = false
            }
            .task(id: previewed) {
                guard let previewed, (try? await Task.sleep(for: previewed.playDuration)) != nil else { return }
                self.previewed = nil
            }
            .onChange(of: session.messages.last?.id) { _, _ in
                if chimes, session.messages.last?.role == .assistant {
                    NSSound(named: "Glass")?.play()
                }
            }
    }

    private func hintBubble(_ hint: String) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.xs) {
            Text(hint)
                .font(DS.Font.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if session.isDownloadingPackages {
                ProgressView(value: session.packageDownloadProgress)
                    .progressViewStyle(.linear)
                    .tint(DS.Color.accent)
            }
        }
        .padding(.horizontal, DS.Space.l)
        .padding(.vertical, DS.Space.m)
        .frame(width: Self.hintWidth, alignment: .leading)
        .fixedSize(horizontal: false, vertical: true)
        .dsFloating()
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("assistant.avatar.hint")
        .allowsHitTesting(false)
        .transition(.opacity)
    }

    private var avatarControl: some View {
        Color.clear
            .frame(width: Self.size, height: Self.size)
            .overlay {
                AssistantAvatarView(expression: expression, tint: tint, fidgets: isActive)
                    .allowsHitTesting(false)
            }
            .contentShape(Circle())
            .onHover { isHovered = $0 }
            .gesture(
                moveGesture.exclusively(before: TapGesture().onEnded { showsChat.toggle() })
            )
            .popover(isPresented: $showsChat, arrowEdge: opensToRight ? .trailing : .leading) {
                AssistantView(session: session)
                    .frame(width: Self.chatSize.width, height: Self.chatSize.height)
            }
            .onChange(of: showsChat) { _, open in
                if open { session.onChatOpened() }
            }
            .contextMenu { options }
            .help("Click to chat with Drusio, drag to move, right-click to customise")
            .accessibilityElement()
            .accessibilityLabel("Drusio")
            .accessibilityIdentifier("assistant.avatar")
            .accessibilityValue(expression.displayName)
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { showsChat.toggle() }
    }

    private var moveGesture: some Gesture {
        // The local frame moves under the pointer. Measure every event in the window instead.
        DragGesture(minimumDistance: 5, coordinateSpace: .global)
            .updating($dragTranslation) { value, translation, transaction in
                transaction.disablesAnimations = true
                translation = value.translation
            }
            .onChanged { _ in
                if showsChat { showsChat = false }
            }
            .onEnded { value in
                let final = clamp(CGSize(
                    width: CGFloat(savedOffsetX) + value.translation.width,
                    height: CGFloat(savedOffsetY) + value.translation.height
                ))
                savedOffsetX = Double(final.width)
                savedOffsetY = Double(final.height)
            }
    }

    private func clamp(_ raw: CGSize) -> CGSize {
        let footprint = Self.size + 2 * Self.edgeMargin
        let minX = min(0, footprint - containerSize.width)
        let minY = min(0, footprint - containerSize.height)
        return CGSize(
            width: min(max(raw.width, minX), 0),
            height: min(max(raw.height, minY), 0)
        )
    }

    @ViewBuilder
    private var options: some View {
        Button("Hide Drusio Icon") {
            showsChat = false
            showDrusioAvatar = false
        }
        Button("Open Drusio in Separate Window") {
            showsChat = false
            openWindow(id: AssistantWindow.id)
        }
        if savedOffsetX != 0 || savedOffsetY != 0 {
            Button("Reset Position") {
                withAnimation(DS.Motion.respecting(reduceMotion, DS.Motion.snappy)) {
                    savedOffsetX = 0
                    savedOffsetY = 0
                }
            }
        }
        if session.isDownloadingPackages {
            Button("Pause Package Download") {
                session.cancelPackageDownload()
            }
        } else if !session.hasAllPackagesCached {
            Button(
                session.isUsingExternalAPI
                    ? "Download Drusio Help Index"
                    : "Download Drusio Packages (\(session.selectedPreset.shortBadge))"
            ) {
                session.downloadPackagesNow()
            }
        }
        Divider()
        Toggle("Hints", isOn: $showsHints)
        Picker("Color", selection: $tint) {
            ForEach(AssistantAvatarTint.allCases) { choice in
                Text(choice.displayName).tag(choice)
            }
        }
        Picker("Activity", selection: $isActive) {
            Text("Active").tag(true)
            Text("Quiet").tag(false)
        }
        .pickerStyle(.inline)
        Toggle("Fold When Thinking", isOn: $foldsWhenThinking)
        Toggle("Chime When an Answer Arrives", isOn: $chimes)
        Divider()
        Menu("Preview Expression") {
            ForEach(AssistantExpression.allCases) { expression in
                Button(expression.displayName) {
                    previewed = expression
                }
            }
        }
    }
}
