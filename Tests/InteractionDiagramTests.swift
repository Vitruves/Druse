// SPDX-License-Identifier: Apache-2.0
import XCTest
import AppKit
@testable import Druse

final class InteractionDiagramTests: XCTestCase {
    let ligand = [Atom(id: 0, element: .O, position: .zero),
                  Atom(id: 1, element: .C, position: SIMD3(1.4, 0, 0))]
    let protein = [Atom(id: 0, element: .N, position: SIMD3(0, 2.8, 0),
                        name: "NZ", residueName: "LYS", residueSeq: 13, chainID: "B")]
    let contact = MolecularInteraction(id: 0, ligandAtomIndex: 0, proteinAtomIndex: 0,
                                       type: .hbond, distance: 2.8, ligandPosition: .zero,
                                       proteinPosition: SIMD3(0, 2.8, 0))

    func testReorderedDepictionAndContactSelection() throws {
        let coords = try XCTUnwrap(RDKitBridge.compute2DCoords(smiles: "CO"))
        let reordered = try XCTUnwrap(alignDepiction(coords, toHeavyAtoms: ligand, bonds: [
            Bond(id: 0, atomIndex1: 0, atomIndex2: 1)
        ]))
        XCTAssertEqual(reordered.atomicNums, [8, 6])
        var invalid = contact
        invalid.distance = .nan
        var missing = contact
        missing.proteinAtomIndex = 99
        let scene = try XCTUnwrap(buildDiagramScene(coords: reordered, interactions: [contact, invalid, missing],
                                                     ligandAtoms: ligand, proteinAtoms: protein))
        XCTAssertEqual(scene.drawnCount(.hbond), 1)
        let residue = try XCTUnwrap(scene.residues.first)
        XCTAssertEqual(residue.interactions.count, 1)
        XCTAssertEqual(residue.closestDistance, 2.8, accuracy: 1e-5)
        XCTAssertTrue(residue.matches("lys13(B)"))
        XCTAssertTrue(residue.matches("LYS 13"))
        XCTAssertTrue(residue.matches("h-bond"))
        XCTAssertFalse(residue.matches("Ala"))
        XCTAssertTrue(residue.contains(residue.center))
    }

    func testNonFiniteLayoutIsRejected() {
        let coords = RDKitBridge.Coords2D(positions: [.zero, CGPoint(x: CGFloat.nan, y: 1)],
                                         atomicNums: [8, 6], bonds: [(0, 1, 1)], isAromatic: [false, false])
        XCTAssertNil(buildDiagramScene(coords: coords, interactions: [contact], ligandAtoms: ligand, proteinAtoms: protein))
    }

    @MainActor
    func testDiagramExportsAreReadable() throws {
        let coords = try XCTUnwrap(RDKitBridge.compute2DCoords(smiles: "OC"))
        let scene = try XCTUnwrap(buildDiagramScene(coords: coords, interactions: [contact],
                                                     ligandAtoms: ligand, proteinAtoms: protein))
        let png = try InteractionDiagramView.exportData(scene, as: .png)
        try saveSnapshot(png, named: "Interaction diagram")
        let pdf = try InteractionDiagramView.exportData(scene, as: .pdf)
        let provider = try XCTUnwrap(CGDataProvider(data: pdf as CFData))
        XCTAssertEqual(CGPDFDocument(provider)?.numberOfPages, 1)
        let svg = try InteractionDiagramView.exportData(scene, as: .svg)
        XCTAssertTrue(XMLParser(data: svg).parse())
        XCTAssertTrue(String(decoding: svg, as: UTF8.self).contains("Lys13"))
    }

    @MainActor
    func testChargeAndHydrogensStayInsideTheContactOutline() throws {
        let coords = try XCTUnwrap(RDKitBridge.compute2DCoords(smiles: "OC"))
        let scene = try XCTUnwrap(buildDiagramScene(coords: coords, interactions: [contact],
                                                     ligandAtoms: ligand, proteinAtoms: protein))
        let residue = try XCTUnwrap(scene.residues.first)
        let sideChain = try XCTUnwrap(residue.sideChain)
        let index = try XCTUnwrap(residue.contactAtoms.keys.first)
        let label = try XCTUnwrap(sideChain.labels[index])
        let bounds = sideChain.bounds(at: index, highlighted: true)
        XCTAssertTrue(label.text.contains("H₃"))
        XCTAssertEqual(label.charge, "+")
        XCTAssertTrue(residue.contains(label.chargeCenter))
        XCTAssertTrue(bounds.contains(label.chargeCenter))
        let atom = sideChain.positions[index]
        let neighbor = sideChain.positions[try XCTUnwrap(sideChain.neighbors[index].first)]
        XCTAssertLessThan((neighbor.x - atom.x) * (label.chargeCenter.x - atom.x), 0)
        let line = try XCTUnwrap(scene.lines.first)
        let distance = CGRect(x: line.labelCenter.x - line.labelSize.width / 2,
                              y: line.labelCenter.y - line.labelSize.height / 2,
                              width: line.labelSize.width, height: line.labelSize.height)
        XCTAssertFalse(distance.intersects(bounds))
        XCTAssertFalse(distance.intersects(scene.ligand.bounds(at: 0, highlighted: true)))
    }

    /// Templates have one bond length and regular angles; they are only ever moved rigidly.
    func testSideChainTemplatesAreRegular() {
        for (name, template) in sideChainTemplates {
            for bond in template.bonds {
                let a = template.atoms[bond.from].offset, b = template.atoms[bond.to].offset
                XCTAssertEqual(hypot(a.x - b.x, a.y - b.y), kDiagramBondLength, accuracy: 0.3, name)
            }
            // Cα is the origin: the angle Cα–X–Y at each atom bonded to it.
            for link in template.backboneLinks {
                let p = template.atoms[link].offset
                XCTAssertEqual(hypot(p.x, p.y), kDiagramBondLength, accuracy: 0.3, name)
                for bond in template.bonds where bond.from == link || bond.to == link {
                    let q = template.atoms[bond.from == link ? bond.to : bond.from].offset
                    let cosine = (-p.x * (q.x - p.x) - p.y * (q.y - p.y)) / (kDiagramBondLength * kDiagramBondLength)
                    XCTAssertEqual(acos(cosine) * 180 / .pi, name == "PRO" ? 108 : 120, accuracy: 1, name)
                }
            }
        }
    }

    func testProtonationFollowsNamesHydrogensAndContacts() throws {
        typealias State = (template: SideChainTemplate, chemistry: SideChainChemistry)
        func state(_ residue: String, hydrogens: [String: Int]? = nil, hint: [String: Bool] = [:]) throws -> State {
            let template = try XCTUnwrap(sideChainTemplates[canonicalResidueName(residue)])
            var hints: [Int: Bool] = [:]
            for (i, atom) in template.atoms.enumerated() { hints[i] = hint[atom.name] }
            return (template, template.chemistry(
                residueName: residue,
                explicitHydrogens: hydrogens.map { found in template.atoms.map { found[$0.name] ?? 0 } },
                externalBonds: Array(repeating: 0, count: template.atoms.count), doubleBondHint: hints))
        }
        func atom(_ state: State, _ name: String) throws -> [Int] {
            let i = try XCTUnwrap(state.template.atoms.firstIndex { $0.name == name })
            return [state.chemistry.hydrogens[i], state.chemistry.charges[i]]
        }

        // Residue names: a plain histidine is the Nε–H tautomer.
        XCTAssertEqual(try atom(state("HIS"), "NE2"), [1, 0])
        XCTAssertEqual(try atom(state("HIS"), "ND1"), [0, 0])
        XCTAssertEqual(try atom(state("HID"), "ND1"), [1, 0])
        XCTAssertEqual(try atom(state("HID"), "NE2"), [0, 0])
        XCTAssertEqual(try atom(state("HIP"), "ND1"), [1, 1])
        XCTAssertEqual(try atom(state("HIP"), "NE2"), [1, 0])
        XCTAssertEqual(try atom(state("LYS"), "NZ"), [3, 1])
        XCTAssertEqual(try atom(state("LYN"), "NZ"), [2, 0])
        XCTAssertEqual(try atom(state("ARG"), "NH1"), [2, 1])
        XCTAssertEqual(try atom(state("ARG"), "NE"), [1, 0])
        XCTAssertEqual(try atom(state("ASH"), "OD2"), [1, 0])
        XCTAssertEqual(try atom(state("CYM"), "SG"), [0, -1])
        XCTAssertEqual(try atom(state("TYM"), "OH"), [0, -1])

        // Hydrogens in the structure decide, whatever the name.
        XCTAssertEqual(try atom(state("HIS", hydrogens: ["ND1": 1]), "ND1"), [1, 0])
        XCTAssertEqual(try atom(state("HIS", hydrogens: ["ND1": 1]), "NE2"), [0, 0])
        XCTAssertEqual(try atom(state("LYS", hydrogens: ["NZ": 2]), "NZ"), [2, 0])
        XCTAssertEqual(try atom(state("ASP", hydrogens: ["OD1": 1]), "OD1"), [1, 0])
        XCTAssertEqual(try atom(state("ASP", hydrogens: ["OD1": 1]), "OD2"), [0, 0])

        // Where both leave the form open, the contact does: the contacting carboxylate O is the O⁻,
        // and a plain histidine N facing a ligand atom without hydrogen is the N–H.
        XCTAssertEqual(try atom(state("ASP", hint: ["OD1": false]), "OD1"), [0, -1])
        XCTAssertEqual(try atom(state("ASP", hint: ["OD1": false]), "OD2"), [0, 0])
        XCTAssertEqual(try atom(state("HIS", hint: ["ND1": false]), "ND1"), [1, 0])

        // Every N, O and S has its valence filled in every state.
        for residue in sideChainTemplates.keys.sorted() + ["HID", "HIE", "HIP", "ASH", "GLH", "LYN", "CYM", "TYM"] {
            let (template, chemistry) = try state(residue)
            var bonds = Array(repeating: 0, count: template.atoms.count)
            for bond in chemistry.bonds { bonds[bond.from] += bond.order; bonds[bond.to] += bond.order }
            for link in template.backboneLinks { bonds[link] += 1 }
            for (i, atom) in template.atoms.enumerated() where atom.element != .C && !(residue == "PRO" && atom.name == "N") {
                XCTAssertEqual(bonds[i] + chemistry.hydrogens[i] - chemistry.charges[i], atom.element == .N ? 3 : 2,
                               "\(residue) \(atom.name)")
            }
        }
    }

    /// The pyrrolidine ring closes on Cα, which the label covers: it stays a regular pentagon whatever the label's width.
    func testProlineRingIsARegularPentagon() throws {
        let proline = [Atom(id: 0, element: .C, position: SIMD3(0, 3.8, 0), name: "CD",
                            residueName: "PRO", residueSeq: 1234, chainID: "B")]
        var chPi = contact
        chPi.type = .chPi
        chPi.distance = 3.8
        chPi.proteinPosition = proline[0].position
        let coords = try XCTUnwrap(RDKitBridge.compute2DCoords(smiles: "OC"))
        let scene = try XCTUnwrap(buildDiagramScene(coords: coords, interactions: [chPi],
                                                     ligandAtoms: ligand, proteinAtoms: proline))
        let residue = try XCTUnwrap(scene.residues.first)
        let ring = try XCTUnwrap(residue.sideChain)
        XCTAssertEqual(residue.backboneLinks.count, 2)
        let alpha = residue.backboneLinks[0].origin
        XCTAssertEqual(residue.backboneLinks[1].origin, alpha)
        // Cα, CB, CG, CD, N: five equal sides, five 108° corners.
        let corners = [alpha] + ring.positions
        for i in corners.indices {
            let here = corners[i], previous = corners[(i + 4) % 5], next = corners[(i + 1) % 5]
            XCTAssertEqual(hypot(next.x - here.x, next.y - here.y), kDiagramBondLength, accuracy: 0.5)
            let turn = (atan2(previous.y - here.y, previous.x - here.x) - atan2(next.y - here.y, next.x - here.x)).magnitude
            XCTAssertEqual(min(turn, 2 * .pi - turn) * 180 / .pi, 108, accuracy: 1)
        }
    }

    /// RDKit draws a nitro group charge-separated; a ligand read without charges must not get N(=O)–OH.
    func testLigandChargesFitTheDepictedBonds() throws {
        let nitromethane = RDKitBridge.Coords2D(
            positions: [.zero, CGPoint(x: 1.3, y: 0.75), CGPoint(x: 1.3, y: 2.25), CGPoint(x: 2.6, y: 0)],
            atomicNums: [6, 7, 8, 8], bonds: [(0, 1, 1), (1, 2, 2), (1, 3, 1)],
            isAromatic: Array(repeating: false, count: 4))
        let atoms = [Element.C, .N, .O, .O].enumerated().map { Atom(id: $0.offset, element: $0.element, position: .zero) }
        let scene = try XCTUnwrap(buildDiagramScene(coords: nitromethane, interactions: [contact],
                                                     ligandAtoms: atoms, proteinAtoms: protein))
        let labels = scene.ligand.labels
        XCTAssertEqual([labels[1]?.text, labels[1]?.charge], ["N", "+"])
        XCTAssertEqual([labels[2]?.text, labels[2]?.charge], ["O", ""])
        XCTAssertEqual([labels[3]?.text, labels[3]?.charge], ["O", "−"])
    }

    /// A backbone N–H contact is drawn as the amide on Cα with the peptide bond cut, not as a tag on the label.
    @MainActor
    func testBackboneContactDrawsTheAmide() throws {
        // A strained structure: the carbonyl O of the previous residue sits within bonding
        // distance of N, and Hα is closer to N than to Cα. Neither is a bond to N.
        let receptor = [
            Atom(id: 0, element: .N, position: SIMD3(0, 2.9, 0), name: "N", residueName: "MET", residueSeq: 318),
            Atom(id: 1, element: .C, position: SIMD3(0, 4.3, 0.5), name: "CA", residueName: "MET", residueSeq: 318),
            Atom(id: 2, element: .C, position: SIMD3(1.2, 2.9, 0.6), name: "C", residueName: "TYR", residueSeq: 317),
            Atom(id: 3, element: .O, position: SIMD3(1.1, 3.9, -0.9), name: "O", residueName: "TYR", residueSeq: 317)
        ]
        let hydrogens = [
            Atom(id: 4, element: .H, position: SIMD3(-0.9, 2.5, 0), name: "H", residueName: "MET", residueSeq: 318),
            Atom(id: 5, element: .H, position: SIMD3(0, 3.6, 0.7), name: "HA", residueName: "MET", residueSeq: 318)
        ]
        var hbond = contact
        hbond.distance = 2.9
        hbond.proteinPosition = receptor[0].position
        let coords = try XCTUnwrap(RDKitBridge.compute2DCoords(smiles: "OC"))
        let scene = try XCTUnwrap(buildDiagramScene(coords: coords, interactions: [hbond], ligandAtoms: ligand,
                                                     proteinAtoms: receptor, proteinHydrogens: hydrogens))
        let residue = try XCTUnwrap(scene.residues.first)
        let amide = try XCTUnwrap(residue.sideChain)
        XCTAssertEqual(amide.atomicNums, [7])
        XCTAssertEqual(amide.labels[0]?.text.sorted(), ["H", "N"])
        XCTAssertEqual(amide.labels[0]?.charge, "")
        XCTAssertEqual(residue.backboneLinks.map(\.atom), [0])
        XCTAssertEqual(residue.chainBreaks.count, 1)

        // The contact leaves N along its free valence: 120° from Cα and from the cut peptide bond.
        let n = amide.positions[0]
        let ligandEnd = try XCTUnwrap(scene.lines.first).from
        func angle(_ a: CGPoint, _ b: CGPoint) -> CGFloat {
            (atan2(a.y - n.y, a.x - n.x) - atan2(b.y - n.y, b.x - n.x)).magnitude * 180 / .pi
        }
        for bonded in [residue.center, residue.chainBreaks[0].end] {
            let between = angle(bonded, ligandEnd)
            XCTAssertEqual(min(between, 360 - between), 120, accuracy: 2)
        }
    }

    @MainActor
    func testMixedContactsAreReadableAcrossChains() throws {
        let coords = try XCTUnwrap(RDKitBridge.compute2DCoords(smiles: "NC(=O)c1ccc(O)cc1"))
        let atoms = coords.atomicNums.enumerated().map { index, z in
            Atom(id: index, element: Element(rawValue: z) ?? .C,
                 position: SIMD3(Float(coords.positions[index].x), Float(coords.positions[index].y), 0))
        }
        let examples: [(Int, Element, String, String, Int, String, MolecularInteraction.InteractionType, Float)] = [
            (0, .O, "OD1", "ASP", 51, "A", .hbond, 2.8),
            (2, .N, "NZ", "LYS", 13, "B", .hbond, 3.1),
            (4, .C, "CD1", "PHE", 89, "A", .piStack, 4.0),
            (5, .C, "CB", "VAL", 30, "B", .hydrophobic, 3.8),
            (7, .O, "OG", "SER", 14, "B", .hbond, 2.7),
            (9, .C, "CD1", "LEU", 35, "A", .hydrophobic, 3.6)
        ]
        let receptor = examples.enumerated().map { index, e in
            Atom(id: index, element: e.1, position: atoms[e.0].position + SIMD3(0, 0, e.7),
                 name: e.2, residueName: e.3, residueSeq: e.4, chainID: e.5)
        }
        let contacts = examples.enumerated().map { index, e in
            MolecularInteraction(id: index, ligandAtomIndex: e.0, proteinAtomIndex: index,
                                 type: e.6, distance: e.7, ligandPosition: atoms[e.0].position,
                                 proteinPosition: receptor[index].position)
        }
        let scene = try XCTUnwrap(buildDiagramScene(coords: coords, interactions: contacts,
                                                     ligandAtoms: atoms, proteinAtoms: receptor))
        XCTAssertEqual(scene.residues.count, 6)
        XCTAssertEqual(scene.lines.count, 4)
        XCTAssertTrue(scene.residues.allSatisfy { scene.bounds.contains($0.bubbleRect) })
        for (i, residue) in scene.residues.enumerated() {
            for other in scene.residues[..<i] {
                XCTAssertFalse(residue.bubbleRect.intersects(other.bubbleRect), "\(residue.label) overlaps \(other.label)")
            }
            XCTAssertFalse(scene.ligand.positions.contains { residue.bubbleRect.contains($0) }, "\(residue.label) covers the ligand")
        }
        let png = try InteractionDiagramView.exportData(scene, as: .png)
        try saveSnapshot(png, named: "Multi-chain interaction diagram")
    }
}
