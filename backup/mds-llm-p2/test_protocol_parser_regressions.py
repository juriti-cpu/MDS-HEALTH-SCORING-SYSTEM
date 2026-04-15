from __future__ import print_function

import importlib.util
import os
import unittest


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
PROTO_DUMP_DIR = os.path.join(
    REPO_ROOT,
    "proto_dump",
    "20260225T083621Z",
    "10.197.155.114",
)


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ProtocolParserRegressionTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.on_switch = _load_module(
            os.path.join(HERE, "on_switch_health_scorer.py"),
            "on_switch_health_scorer_test",
        )
        cls.off_switch = _load_module(
            os.path.join(HERE, "mds_protocol_parse.py"),
            "mds_protocol_parse_test",
        )

    def _read_dump(self, filename):
        path = os.path.join(PROTO_DUMP_DIR, filename)
        with open(path) as f:
            return f.read()

    def test_flogi_table_format_is_parsed_per_vsan(self):
        parsed = self.on_switch.parse_flogi_database(self._read_dump("flogi_database.txt"))
        self.assertIn(1, parsed)
        self.assertEqual(3, parsed[1]["flogi_total"])
        self.assertEqual(2, parsed[1]["flogi_max_per_interface"])
        self.assertEqual(2, parsed[1]["flogi_distinct_node_names"])

    def test_fcns_statistics_keeps_registration_and_deregistration_separate(self):
        text = self._read_dump("fcns_statistics.txt")
        parsed_live = self.on_switch.parse_fcns_statistics(text)
        parsed_offline = self.off_switch.parse_fcns_statistics(text)

        for parsed in (parsed_live, parsed_offline):
            self.assertEqual(481, parsed[1]["fcns_registration_requests_received"])
            self.assertEqual(0, parsed[1]["fcns_deregistration_requests_received"])
            self.assertEqual(205, parsed[1]["fcns_queries_received"])
            self.assertEqual(110, parsed[1]["fcns_queries_sent"])

    def test_zone_status_does_not_mark_missing_active_db_as_available(self):
        parsed = self.on_switch.parse_zone_status(self._read_dump("zone_status.txt"))
        self.assertEqual(0, parsed[1]["zone_active_db_available"])
        self.assertEqual(124, parsed[1]["zone_full_db_bytes"])
        self.assertEqual(1, parsed[1]["zone_hard_zoning_enabled"])

    def test_fcdomain_statistics_captures_non_disruptive_reconfigs(self):
        parsed = self.on_switch.parse_fcdomain_statistics(self._read_dump("fcdomain_statistics.txt"))
        self.assertEqual(1, parsed[1]["fcdomain_principal_switch_selections"])
        self.assertEqual(1, parsed[1]["fcdomain_non_disruptive_reconfigs"])
        self.assertEqual(0, parsed[1]["fcdomain_disruptive_reconfigs"])

    def test_fspf_vsan_output_captures_packet_and_state_metrics(self):
        parsed = self.on_switch.parse_fspf(self._read_dump("fspf_vsan_1.txt"), 1)
        self.assertEqual(1, parsed[1]["fspf_operational_up"])
        self.assertEqual(26, parsed[1]["fspf_local_domain_id"])
        self.assertEqual(2, parsed[1]["fspf_lsr_count"])
        self.assertEqual(127565, parsed[1]["fspf_tx_hello"])
        self.assertEqual(127767, parsed[1]["fspf_rx_hello"])

    def test_fspf_database_derives_interface_metrics_from_lsdb(self):
        sample = """
FSPF Link State Database for VSAN 1 Domain 0x1a(26)
LSR Type                = 1
Advertising domain ID   = 0x1a(26)
Number of links         = 2
    NbrDomainId           IfIndex(Interface Name)  NbrIfIndex  Link Type   Cost
    ---------------------------------------------------------------------------
      0xef(239)  0x00010004(               fc1/5)  0x00010512        P2P    125
      0xef(239)  0x0001000c(              fc1/13)  0x0001051e        P2P    125

FSPF Link State Database for VSAN 1 Domain 0xef(239)
LSR Type                = 1
Advertising domain ID   = 0xef(239)
Number of links         = 2
    NbrDomainId           IfIndex(Interface Name)  NbrIfIndex  Link Type   Cost
    ---------------------------------------------------------------------------
       0x1a(26)  0x00010512(              fc6/19)  0x00010004        P2P    125
       0x1a(26)  0x0001051e(              fc6/31)  0x0001000c        P2P    125
"""
        parsed = self.on_switch.parse_fspf_database(sample, 1, local_domain_id=26)
        self.assertEqual(2, parsed[1]["fspf_db_domain_count"])
        self.assertEqual(4, parsed[1]["fspf_db_total_links"])
        self.assertEqual(2, parsed[1]["fspf_intf_count"])
        self.assertEqual(2, parsed[1]["fspf_intf_full_count"])
        self.assertEqual(125, parsed[1]["fspf_intf_cost_min"])
        self.assertEqual(125, parsed[1]["fspf_intf_cost_max"])
        self.assertEqual(1, parsed[1]["fspf_intf_distinct_neighbor_count"])


if __name__ == "__main__":
    unittest.main()
