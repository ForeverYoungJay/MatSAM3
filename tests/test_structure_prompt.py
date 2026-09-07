import numpy as np

from matsam3.structure_prompt import StructureProposal, deduplicate_proposals


def test_deduplicate_proposals_keeps_highest_score():
    proposals = [
        StructureProposal((0.5, 0.5, 0.4, 0.4), "a", 0.9),
        StructureProposal((0.5, 0.5, 0.4, 0.4), "b", 0.1),
        StructureProposal((0.1, 0.1, 0.1, 0.1), "c", 0.2),
    ]
    result = deduplicate_proposals(proposals)
    assert len(result) == 2
    assert result[0].source == "a"


def test_structure_proposal_serialization():
    proposal = StructureProposal((0.5, 0.5, 0.2, 0.2), "grid", 0.0)
    assert proposal.to_dict()["source"] == "grid"
