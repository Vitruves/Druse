// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// What the Assistant's 3D avatar is doing. `AssistantSession.expression` picks one from the session's
/// state; `pose(at:)` turns it into motion.
enum AssistantExpression: String, CaseIterable, Identifiable, Sendable {
    // At rest
    case asleep, idle, lookingAround, stretching, dozing
    // Getting ready and paying attention
    case waking, greeting, listening, thinking, concentrating
    // Acting out what was asked while the answer is generated
    case writing, docking, preparing, scanningPocket, screening, designing, analyzing, presenting
    // Reacting to how the answer turned out
    case proud, happy, doubtful, dismayed, startled

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .asleep: "Asleep"
        case .idle: "Idle"
        case .lookingAround: "Looking Around"
        case .stretching: "Stretching"
        case .dozing: "Dozing"
        case .waking: "Waking Up"
        case .greeting: "Greeting"
        case .listening: "Listening"
        case .thinking: "Thinking"
        case .concentrating: "Concentrating"
        case .writing: "Writing"
        case .docking: "Docking"
        case .preparing: "Preparing"
        case .scanningPocket: "Scanning the Pocket"
        case .screening: "Screening"
        case .designing: "Designing"
        case .analyzing: "Analyzing"
        case .presenting: "Presenting"
        case .proud: "Proud"
        case .happy: "Happy"
        case .doubtful: "Doubtful"
        case .dismayed: "Dismayed"
        case .startled: "Startled"
        }
    }

    /// How long the expression plays when triggered as a reaction or a preview. The one-shot
    /// expressions get the length of their choreography; the looping ones a few cycles.
    var playDuration: Duration {
        switch self {
        case .startled: .seconds(1.4)
        case .happy: .seconds(2)
        case .greeting: .seconds(2.4)
        case .proud: .seconds(2.6)
        case .lookingAround: .seconds(3)
        case .stretching, .doubtful, .dismayed: .seconds(3.5)
        default: .seconds(6)
        }
    }

    /// The expression that acts out a bundled documentation topic (`AssistantDocTopic.id`), or nil
    /// for an id this build does not know.
    init?(topicID: String) {
        switch topicID {
        case "cli_headless", "drusescript_syntax":
            self = .writing
        case "prep_cleanup_repair", "prep_protonation_charges", "guide_preparation_choices":
            self = .preparing
        case "selection_subsets", "pocket_gridbox":
            self = .scanningPocket
        case "dock_core_algorithms", "dock_constraints_flex_covalent", "refinement_rescoring",
             "guide_docking_choices", "guide_troubleshooting_docking":
            self = .docking
        case "virtual_screening", "guide_qsar_leadopt_strategy":
            self = .screening
        case "ligands_import_prep", "ligands_props_admet", "lead_optimization":
            self = .designing
        case "qsar_studio", "interpret_scoring_functions", "interpret_poses_validity",
             "interpret_interactions_plif", "interpret_qsar_admet":
            self = .analyzing
        case "structures_chains", "visualization_export", "drusio_assistant":
            self = .presenting
        default:
            return nil
        }
    }

    /// What the avatar does `elapsed` seconds into a rest: mostly `idle`, with a glance and a stretch
    /// in every half minute, then `dozing` once nothing has happened for two minutes. `time` is the
    /// clock to pass to `pose(at:)`.
    static func resting(after elapsed: TimeInterval) -> (expression: AssistantExpression, time: TimeInterval) {
        let dozeDelay: TimeInterval = 120
        if elapsed >= dozeDelay { return (.dozing, elapsed - dozeDelay) }
        let cycle = elapsed.truncatingRemainder(dividingBy: 30)
        switch cycle {
        case 9..<12: return (.lookingAround, cycle - 9)
        case 21..<24.5: return (.stretching, cycle - 21)
        default: return (.idle, elapsed)
        }
    }
}
