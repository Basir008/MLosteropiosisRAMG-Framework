"""
Ontology loader for SNOMED-CT, RadLex, and LOINC TTL files.

Loads RDF/Turtle files into rdflib Graphs and provides
label and URI lookup utilities for the knowledge graph builder.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class OntologyLoader:
    """
    Loads and queries SNOMED-CT, RadLex, and LOINC ontologies.

    Uses rdflib for RDF/Turtle parsing. Provides concept label
    and URI lookups for enriching the patient knowledge graph.
    """

    ONTOLOGY_FILES = {
        "snomed": "snomed_bone.ttl",
        "radlex": "radlex_bone.ttl",
        "loinc":  "loinc_bone.ttl",
    }

    def __init__(self, ontology_dir: str) -> None:
        """
        Parameters
        ----------
        ontology_dir : str
            Directory containing the three TTL files.
        """
        self.ontology_dir = Path(ontology_dir)
        self._graphs: Dict[str, object] = {}
        self._loaded = False

    def load(self) -> bool:
        """
        Load all TTL ontology files.

        Returns
        -------
        bool
            True if all files loaded successfully, False otherwise.
        """
        try:
            import rdflib
        except ImportError:
            logger.warning("rdflib not available — ontology loading skipped.")
            return False

        success = True
        for name, filename in self.ONTOLOGY_FILES.items():
            path = self.ontology_dir / filename
            if not path.exists():
                logger.warning("Ontology file not found: %s", path)
                success = False
                continue
            try:
                g = rdflib.Graph()
                g.parse(str(path), format="turtle")
                self._graphs[name] = g
                n_triples = len(g)
                logger.info("Loaded %s: %d triples from %s", name, n_triples, filename)
            except Exception as exc:
                logger.error("Failed to load %s: %s", filename, exc)
                success = False

        self._loaded = len(self._graphs) > 0
        return success

    def get_label(self, uri: str) -> Optional[str]:
        """
        Look up rdfs:label for a concept URI across all loaded graphs.

        Parameters
        ----------
        uri : str
            Full URI string (e.g. 'http://snomed.info/id/64859006').

        Returns
        -------
        str or None
        """
        if not self._loaded:
            return None

        try:
            import rdflib
            uri_ref = rdflib.URIRef(uri)
            rdfs_label = rdflib.RDFS.label

            for g in self._graphs.values():
                for _, _, label in g.triples((uri_ref, rdfs_label, None)):
                    return str(label)
        except Exception as exc:
            logger.debug("Label lookup failed for %s: %s", uri, exc)

        return None

    def get_all_concepts(self) -> List[Dict]:
        """
        Retrieve all owl:Class concepts across loaded ontologies.

        Returns
        -------
        List[Dict]
            Each dict: {uri, label, source}.
        """
        if not self._loaded:
            return []

        concepts: List[Dict] = []
        try:
            import rdflib
            owl_class = rdflib.OWL.Class
            rdfs_label = rdflib.RDFS.label

            for source, g in self._graphs.items():
                for cls in g.subjects(rdflib.RDF.type, owl_class):
                    label_val = None
                    for _, _, lbl in g.triples((cls, rdfs_label, None)):
                        label_val = str(lbl)
                        break
                    concepts.append({
                        "uri":    str(cls),
                        "label":  label_val,
                        "source": source,
                    })
        except Exception as exc:
            logger.warning("Concept enumeration failed: %s", exc)

        return concepts

    def is_loaded(self) -> bool:
        """Return True if at least one ontology file was loaded."""
        return self._loaded
