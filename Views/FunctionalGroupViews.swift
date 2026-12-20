// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// MARK: - Functional group choosers
//
// The catalogue as checkbox lists, shared by the scaffold analog sheet and the Lead Opt step.

/// Two-column checkbox grid over `groups`, bound to a set of group ids. The columns share their
/// width so the toggles of different rows start at the same x position.
struct FunctionalGroupGrid: View {
    let groups: [FunctionalGroup]
    @Binding var selection: Set<String>

    var body: some View {
        LazyVGrid(
            columns: [
                GridItem(.flexible(minimum: 120), alignment: .leading),
                GridItem(.flexible(minimum: 120), alignment: .leading)
            ],
            alignment: .leading,
            spacing: DS.Space.xs
        ) {
            ForEach(groups) { group in
                Toggle(isOn: binding(for: group)) {
                    Text(group.displayName)
                        .font(DS.Font.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .toggleStyle(.checkbox)
                .controlSize(.small)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private func binding(for group: FunctionalGroup) -> Binding<Bool> {
        Binding(
            get: { selection.contains(group.id) },
            set: { on in
                if on { selection.insert(group.id) } else { selection.remove(group.id) }
            }
        )
    }
}

/// A form section listing `groups` as checkboxes, with All and None for the whole list.
struct FunctionalGroupSection: View {
    let title: String
    let groups: [FunctionalGroup]
    @Binding var selection: Set<String>

    var body: some View {
        Section {
            FunctionalGroupGrid(groups: groups, selection: $selection)
        } header: {
            HStack {
                Text(title)
                Spacer()
                Button("All") { selection.formUnion(groups.map(\.id)) }
                Button("None") { selection.subtract(groups.map(\.id)) }
            }
            .buttonStyle(.borderless)
            .controlSize(.small)
        }
    }
}

/// The whole catalogue, one section per category, with presets: the content of a popover that
/// picks which groups an edit may add, or which ones an analog may not contain.
struct FunctionalGroupPopover: View {
    let title: String
    let footnote: String
    @Binding var selection: Set<String>
    /// Ids of the preset the "Default" item restores.
    let defaultSelection: Set<String>
    /// Groups left out of the lists because they mean nothing here.
    var hidden: Set<String> = []

    private var visibleGroups: [FunctionalGroup] {
        FunctionalGroupCatalog.all.filter { !hidden.contains($0.id) }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(title)
                    .font(.headline)
                Text("\(selection.intersection(visibleGroups.map(\.id)).count) of \(visibleGroups.count)")
                    .font(DS.Font.secondary)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                Spacer()
                Menu("Presets") {
                    Button("Default") { selection = defaultSelection }
                    Button("All") { selection = Set(visibleGroups.map(\.id)) }
                    Button("None") { selection = [] }
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
            .padding(.horizontal, DS.Space.l)
            .padding(.vertical, DS.Space.m)

            Form {
                ForEach(FunctionalGroup.Category.allCases, id: \.self) { category in
                    FunctionalGroupSection(
                        title: category.rawValue,
                        groups: visibleGroups.filter { $0.category == category },
                        selection: $selection
                    )
                }
            }
            .formStyle(.grouped)

            Divider()
            Text(footnote)
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(DS.Space.m)
        }
        .frame(width: 420, height: 520)
    }
}
