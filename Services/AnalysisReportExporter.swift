// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - Post-Analysis 2F: Reproducible HTML & Markdown Analysis Report Exporter

enum AnalysisReportFormat: String, Sendable {
    case html
    case markdown
}

struct AnalysisReportInput: Sendable {
    let receptorName: String
    let ligandName: String
    let ligandSMILES: String
    let prepPH: Float
    let scoringMethod: ScoringMethod
    let poseRank: Int
    let result: DockingResult?
    let breakdown: PoseAnalysisReport
    let plifBits: [PLIFBitKey]
    let stability: PoseStabilityReport?
    let svgDepiction: String?
    let druseScriptSnippet: String
    let generatedAt: Date
}

enum AnalysisReportExporter {

    static func render(_ input: AnalysisReportInput, format: AnalysisReportFormat) -> String {
        switch format {
        case .markdown: return renderMarkdown(input)
        case .html:     return renderHTML(input)
        }
    }

    private static func renderMarkdown(_ i: AnalysisReportInput) -> String {
        let iso = ISO8601DateFormatter().string(from: i.generatedAt)
        var lines: [String] = [
            "# Druse Docking & Post-Analysis Report",
            "",
            "- **Generated:** \(iso)",
            "- **Receptor:** \(i.receptorName) (pH \(String(format: "%.1f", i.prepPH)))",
            "- **Ligand:** \(i.ligandName)",
            "- **SMILES:** `\(i.ligandSMILES.isEmpty ? "n/a" : i.ligandSMILES)`",
            "- **Pose:** #\(i.poseRank) · **Scoring:** \(i.scoringMethod.shortLabel)",
            ""
        ]

        if let r = i.result {
            lines += [
                "## Docking Score & Validity",
                "",
                "| Metric | Value |",
                "|---|---|",
                "| Total Score | \(String(format: "%.2f %@", r.energy, i.scoringMethod.unitLabel)) |",
                "| Steric / Hydrophobic / HBond | \(String(format: "%.2f / %.2f / %.2f", r.stericEnergy, r.hydrophobicEnergy, r.hbondEnergy)) |",
                "| Torsion / Intra+Other | \(String(format: "%.2f / %.2f", r.torsionPenalty, r.intraAndOtherEnergy)) |",
                "| PoseBusters Validity | \(r.validity.map { $0.passed ? "PASS" : "FAIL (\($0.failures.joined(separator: ", ")))" } ?? "n/a") |",
                ""
            ]
        }

        let c = i.breakdown.complementarity
        lines += [
            "## Pocket Complementarity & BUPA",
            "",
            "- **ΔSASA:** \(String(format: "%.1f Å² (%.0f%% buried)", c.deltaSASA, c.buriedFraction * 100))",
            "- **Apolar / Polar buried:** \(String(format: "%.1f / %.1f Å²", c.buriedApolarSASA, c.buriedPolarSASA))",
            "- **Shape complementarity:** \(String(format: "%.0f%%", c.shapeComplementarity * 100))",
            "- **Unfilled nearby cavity:** \(String(format: "%.0f Å³", c.unfilledSubpocketVolume))",
            "- **Buried Unsatisfied Polar Atoms (BUPA):** \(i.breakdown.bupas.count)",
            ""
        ]

        if !i.breakdown.bupas.isEmpty {
            lines += ["| Side | Atom | Role | Buried | Penalty (kcal/mol) |", "|---|---|---|---:|---:|"]
            for b in i.breakdown.bupas {
                lines.append(String(format: "| %@ | %@ | %@ | %.0f%% | +%.2f |",
                                    b.side.rawValue, b.label, b.role.rawValue, b.buriedness * 100, b.estimatedPenaltyKcal))
            }
            lines.append("")
        }

        lines += [
            "## Top Residue Energy Hotspots (\(i.breakdown.mode.rawValue))",
            "",
            "| Residue | Total | Steric | Hydro | HBond | Elec | Special | Desolv | Min Å |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        ]
        for r in i.breakdown.residueContributions.prefix(15) {
            lines.append(String(format: "| %@ | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f | %.2f |",
                                r.displayLabel, r.total, r.steric, r.hydrophobic, r.hbond, r.electrostatic,
                                r.special, r.desolvation, r.closestDistance))
        }
        lines.append("")

        if !i.plifBits.isEmpty {
            lines += ["## PLIF Fingerprint Bits (\(i.plifBits.count))", ""]
            lines.append(i.plifBits.sorted().map { "`\($0.canonicalID)`" }.joined(separator: " · "))
            lines.append("")
        }

        if let s = i.stability {
            lines += [
                "## Dynamic Stability Mini-MD (\(Int(s.durationPs)) ps, \(s.usedGBSA ? "OBC-II GBSA" : "Implicit ε=4"))",
                "",
                "- **Verdict:** \(s.verdict.rawValue)",
                "- **Mean / Max / Final Ligand RMSD:** \(String(format: "%.2f / %.2f / %.2f Å", s.meanRMSD, s.maxRMSD, s.finalRMSD))",
                ""
            ]
        }

        lines += [
            "## Reproducibility (DruseScript)",
            "",
            "```bash",
            i.druseScriptSnippet,
            "```"
        ]
        return lines.joined(separator: "\n")
    }

    private static func renderHTML(_ i: AnalysisReportInput) -> String {
        func esc(_ s: String) -> String {
            s.replacingOccurrences(of: "&", with: "&amp;")
                .replacingOccurrences(of: "<", with: "&lt;")
                .replacingOccurrences(of: ">", with: "&gt;")
        }

        let iso = ISO8601DateFormatter().string(from: i.generatedAt)
        let c = i.breakdown.complementarity
        let scoreSummary: String
        if let r = i.result {
            let validBadge = r.validity?.passed == true
                ? "<span class=\"badge ok\">PoseBusters PASS</span>"
                : "<span class=\"badge warn\">PoseBusters CHECK</span>"
            scoreSummary = """
            <div class="grid">
              <div class="metric"><div class="label">Total Score</div><div class="val">\(String(format: "%.2f", r.energy)) <small>\(esc(i.scoringMethod.unitLabel))</small></div></div>
              <div class="metric"><div class="label">ΔSASA (Buried)</div><div class="val">\(String(format: "%.0f Å²", c.deltaSASA)) <small>(\(String(format: "%.0f%%", c.buriedFraction * 100)))</small></div></div>
              <div class="metric"><div class="label">Shape Fit</div><div class="val">\(String(format: "%.0f%%", c.shapeComplementarity * 100))</div></div>
              <div class="metric"><div class="label">BUPAs / Status</div><div class="val">\(i.breakdown.bupas.count) \(validBadge)</div></div>
            </div>
            """
        } else {
            scoreSummary = ""
        }

        var resRows = ""
        for r in i.breakdown.residueContributions.prefix(20) {
            let cls = r.total < -0.1 ? "good" : (r.total > 0.1 ? "bad" : "")
            resRows += """
            <tr>
              <td><code>\(esc(r.displayLabel))</code></td>
              <td class="num \(cls)"><strong>\(String(format: "%+.2f", r.total))</strong></td>
              <td class="num">\(String(format: "%+.2f", r.steric))</td>
              <td class="num">\(String(format: "%+.2f", r.hydrophobic))</td>
              <td class="num">\(String(format: "%+.2f", r.hbond))</td>
              <td class="num">\(String(format: "%+.2f", r.electrostatic))</td>
              <td class="num">\(String(format: "%+.2f", r.special))</td>
              <td class="num">\(String(format: "%+.2f", r.desolvation))</td>
              <td class="num">\(String(format: "%.2f", r.closestDistance))</td>
            </tr>
            """
        }

        var bupaSection = "<p>No buried unsatisfied polar atoms detected.</p>"
        if !i.breakdown.bupas.isEmpty {
            let rows = i.breakdown.bupas.map { b in
                "<tr><td>\(esc(b.side.rawValue))</td><td><code>\(esc(b.label))</code></td><td>\(esc(b.role.rawValue))</td><td class=\"num\">\(String(format: "%.0f%%", b.buriedness * 100))</td><td class=\"num bad\">\(String(format: "+%.2f", b.estimatedPenaltyKcal))</td></tr>"
            }.joined(separator: "\n")
            bupaSection = "<table><thead><tr><th>Side</th><th>Atom</th><th>Role</th><th class=\"num\">Buried</th><th class=\"num\">Penalty</th></tr></thead><tbody>\(rows)</tbody></table>"
        }

        let svgBlock = i.svgDepiction.map { "<div class=\"depiction\">\($0)</div>" } ?? ""
        let plifTags = i.plifBits.sorted().map { "<span class=\"chip\">\(esc($0.canonicalID))</span>" }.joined(separator: " ")
        let stabilitySection: String
        if let stab = i.stability {
            stabilitySection = """
              <h2>Pose Stability Mini-MD</h2>
              <p>Verdict: <strong>\(esc(stab.verdict.rawValue))</strong> &middot;
              Duration: <strong>\(String(format: "%.0f ps", stab.durationPs))</strong> &middot;
              Mean RMSD: <strong>\(String(format: "%.2f Å", stab.meanRMSD))</strong> &middot;
              Max RMSD: <strong>\(String(format: "%.2f Å", stab.maxRMSD))</strong> &middot;
              Final RMSD: <strong>\(String(format: "%.2f Å", stab.finalRMSD))</strong></p>
            """
        } else {
            stabilitySection = ""
        }

        return """
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <title>Druse Report — \(esc(i.ligandName)) in \(esc(i.receptorName))</title>
        <style>
          body { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; color: #18181b; max-width: 960px; margin: 32px auto; padding: 0 24px; line-height: 1.5; }
          h1 { font-size: 24px; margin-bottom: 4px; }
          h2 { font-size: 16px; margin-top: 28px; border-bottom: 1px solid #e4e4e7; padding-bottom: 6px; }
          .meta { color: #52525b; font-size: 13px; margin-bottom: 20px; }
          .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }
          .metric { background: #f4f4f5; border-radius: 10px; padding: 12px 14px; }
          .metric .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #71717a; }
          .metric .val { font-size: 20px; font-weight: 600; margin-top: 4px; }
          table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
          th, td { padding: 6px 8px; border-bottom: 1px solid #ececee; text-align: left; }
          th { font-size: 11px; text-transform: uppercase; color: #71717a; }
          .num { text-align: right; font-variant-numeric: tabular-nums; }
          .good { color: #059669; }
          .bad { color: #dc2626; }
          .badge { font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 600; }
          .badge.ok { background: #d1fae5; color: #065f46; }
          .badge.warn { background: #fef3c7; color: #92400e; }
          .chip { display: inline-block; font-family: ui-monospace, Menlo, monospace; font-size: 11px; background: #eef2ff; color: #3730a3; padding: 3px 7px; border-radius: 6px; margin: 2px; }
          .depiction { border: 1px solid #e4e4e7; border-radius: 10px; padding: 12px; display: inline-block; background: #fff; margin: 8px 0; }
          pre { background: #18181b; color: #f4f4f5; padding: 12px 14px; border-radius: 8px; overflow-x: auto; font-size: 12px; }
        </style>
        </head>
        <body>
          <h1>Druse Structure-Based Post-Analysis Report</h1>
          <div class="meta">
            <strong>Receptor:</strong> \(esc(i.receptorName)) (pH \(String(format: "%.1f", i.prepPH))) &middot;
            <strong>Ligand:</strong> \(esc(i.ligandName)) &middot;
            <strong>Pose:</strong> #\(i.poseRank) (\(esc(i.scoringMethod.shortLabel))) &middot;
            <strong>Generated:</strong> \(esc(iso))<br>
            <strong>SMILES:</strong> <code>\(esc(i.ligandSMILES.isEmpty ? "n/a" : i.ligandSMILES))</code>
          </div>
          \(scoreSummary)
          \(svgBlock)
          <h2>Per-Residue Energy Breakdown (\(esc(i.breakdown.mode.rawValue)))</h2>
          <table>
            <thead><tr><th>Residue</th><th class="num">Total</th><th class="num">Steric</th><th class="num">Hydro</th><th class="num">HBond</th><th class="num">Elec</th><th class="num">Special</th><th class="num">Desolv</th><th class="num">Min Å</th></tr></thead>
            <tbody>\(resRows)</tbody>
          </table>
          <h2>Buried Unsatisfied Polar Atoms (BUPA) &amp; Pocket Fit</h2>
          <p>Free SASA: <strong>\(String(format: "%.1f Å²", c.ligandFreeSASA))</strong> &middot; Complex SASA: <strong>\(String(format: "%.1f Å²", c.ligandComplexSASA))</strong> &middot; Apolar/Polar buried: <strong>\(String(format: "%.1f / %.1f Å²", c.buriedApolarSASA, c.buriedPolarSASA))</strong> &middot; Unfilled cavity: <strong>\(String(format: "%.0f Å³", c.unfilledSubpocketVolume))</strong></p>
          \(bupaSection)
          \(stabilitySection)
          <h2>Protein–Ligand Interaction Fingerprint (PLIF)</h2>
          <div>\(plifTags.isEmpty ? "<em>No PLIF bits</em>" : plifTags)</div>
          <h2>Reproducibility (DruseScript)</h2>
          <pre>\(esc(i.druseScriptSnippet))</pre>
        </body>
        </html>
        """
    }
}
