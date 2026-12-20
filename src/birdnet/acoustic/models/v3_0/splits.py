"""Species that the geo 4.0 model scores on their own and one BirdNET 3.0 class covers.

Most bird classes of BirdNET 3.0 were trained on a species of the eBird taxonomy of
2025. The geo 4.0 model follows the BirdNET+ Taxonomy, which has some populations of
such a species as species of their own: eBird has split them since, or still lists
them as subspecies groups. The class keeps the label of one of them.

A pair is an eBird 2025 subspecies group of the class's species that is a species of
the geo model now. Four pairs rest on other evidence: Hierococcyx tiganada on the
BirdNET+ Taxonomy's split_from, and Erithacus superbus, Syma ochracea and Ptilorrhoa
nigricrissus on eBird 2026 codes, theirs or their groups', that continue the class's.
"""

from __future__ import annotations

# The label files the pairs were checked against: test_split_from_v3_0.py fails when
# the acoustic 3.0 or geo 4.0 model pins other labels, until the pairs are checked
# again.
CHECKED_ACOUSTIC_LABELS = (
  "88d976477fac81127ac8ac4c215c37749d0a6537944112ea606d321317cb7640"
)
CHECKED_GEO_LABELS = "d29ac5169565bc26c89ec406bc969937622f0e41500ef9a40b959a1ec5e83615"

# Scientific name of a species that BirdNET 3.0 has no class for -> that of the
# BirdNET 3.0 class that covers it.
SPLIT_FROM: dict[str, str] = {
  "Bubo nacurutu": "Bubo virginianus",
  "Bubo nigrescens": "Bubo virginianus",
  "Campephilus splendens": "Campephilus haematogaster",
  "Camptostoma caucae": "Camptostoma obsoletum",
  "Camptostoma flaviventre": "Camptostoma obsoletum",
  "Camptostoma napaeum": "Camptostoma obsoletum",
  "Camptostoma pusillum": "Camptostoma obsoletum",
  "Camptostoma sclateri": "Camptostoma obsoletum",
  "Cistothorus paludicola": "Cistothorus palustris",
  "Diglossa melanopis": "Diglossa cyanea",
  "Enicurus frontalis": "Enicurus leschenaulti",
  "Enicurus sinensis": "Enicurus leschenaulti",
  "Erithacus superbus": "Erithacus rubecula",
  "Hierococcyx tiganada": "Hierococcyx bocki",
  "Hypsipetes flavicaudus": "Hypsipetes affinis",
  "Macropygia albicapilla": "Macropygia doreya",
  "Mitrephanes aurantiiventris": "Mitrephanes phaeocercus",
  "Mixornis woodi": "Mixornis gularis",
  "Myophonus flavirostris": "Myophonus caeruleus",
  "Myzomela annabellae": "Myzomela boiei",
  "Oenanthe halophila": "Oenanthe lugens",
  "Patagona peruviana": "Patagona gigas",
  "Ptilorrhoa nigricrissus": "Ptilorrhoa caerulescens",
  "Pycnonotus porphyreus": "Pycnonotus plumosus",
  "Sakesphorus pulchellus": "Sakesphorus canadensis",
  "Syma ochracea": "Syma torotoro",
  "Tanysiptera doris": "Tanysiptera galatea",
  "Tanysiptera margarethae": "Tanysiptera galatea",
  "Tanysiptera nais": "Tanysiptera galatea",
  "Tanysiptera rosseliana": "Tanysiptera galatea",
  "Tringa inornata": "Tringa semipalmata",
  "Turdus phaeopygus": "Turdus albicollis",
  "Xenodacnis petersi": "Xenodacnis parina",
}
