# Auto-generated pure-Python logistic-regression scorer for protocol_health.
# No sklearn / numpy / pickle required.  Python 3.5+ compatible.
#
# Model:  LogisticRegression(C=0.1, class_weight='balanced') + IsotonicRegression calibration
# PR-AUC: 0.9910   Brier: 0.0062   Threshold: 0.335820
# Trained: 2026-03-16T06:12:29.235990+00:00
#
# Usage:
#   from protocol_health_logic import score, FEATURES, THRESHOLD
#   prob = score([z1, z2, ...])          # list of z-scored feature values
#   risk = prob >= THRESHOLD             # True => abnormal
#   health = 1.0 - prob

import math

THRESHOLD = 0.33582

# ---------- 176 z-scored input features (order must match training) ----------
FEATURES = [
    'flogi_total_z',
    'flogi_distinct_port_names_z',
    'flogi_distinct_node_names_z',
    'fcns_total_entries_z',
    'rscn_scr_entries_z',
    'fspf_operational_up_z',
    'fspf_lsr_count_z',
    'fspf_lsr_maxage_z',
    'fcdomain_free_fcids_z',
    'fcdomain_assigned_fcids_z',
    'fcdomain_reserved_fcids_z',
    'sma_total_events_z',
    'sma_alarm_events_z',
    'sma_warning_events_z',
    'sma_falling_events_z',
    'sma_distinct_counters_z',
    'sma_distinct_entities_z',
    'sma_policy_with_events_z',
    'intf_brief_total_ports_z',
    'intf_brief_up_ports_z',
    'intf_brief_used_port_count_z',
    'intf_brief_port_utilization_pct_z',
    'intf_brief_error_state_count_z',
    'intf_brief_mode_F_z',
    'intf_brief_mode_TE_z',
    'intf_brief_status_up_z',
    'intf_brief_status_trunking_z',
    'intf_brief_status_down_z',
    'intf_brief_status_sfpAbsent_z',
    'intf_brief_status_init_z',
    'fc2_port_total_z',
    'fc2_port_up_z',
    'fc2_port_down_z',
    'fc2_flogi_entry_count_z',
    'fc2_flogi_distinct_vsans_z',
    'intf_bb_tx_credit_z',
    'intf_bb_rx_credit_z',
    'intf_bb_rx_remaining_z',
    'intf_bb_tx_remaining_z',
    'sfp_present_z',
    'sfp_rx_power_dBm_z',
    'sfp_tx_power_dBm_z',
    'sfp_temperature_C_z',
    'sfp_voltage_V_z',
    'sfp_current_mA_z',
    'sfp_rx_power_margin_dBm_z',
    'sfp_tx_fault_count_z',
    'env_sensor_count_z',
    'env_sensor_ok_count_z',
    'env_inlet_temp_max_z',
    'env_outlet_temp_max_z',
    'env_asic_temp_max_z',
    'env_cpu_temp_z',
    'env_temp_minor_margin_min_z',
    'log_total_lines_z',
    'log_severity_1_alert_z',
    'log_severity_2_critical_z',
    'log_severity_3_error_z',
    'log_severity_4_warning_z',
    'log_fc2_events_z',
    'log_zone_events_z',
    'log_link_events_z',
    'log_fspf_events_z',
    'log_distinct_facilities_z',
    'fcns_deregistration_requests_received_delta_z',
    'fcns_rscns_received_delta_z',
    'fcns_queries_received_delta_z',
    'fcns_rscns_sent_delta_z',
    'fcns_queries_sent_delta_z',
    'fcns_reject_responses_sent_delta_z',
    'rscn_sw_rscn_sent_delta_z',
    'rscn_sw_rscn_received_delta_z',
    'rscn_sw_rscn_acc_sent_delta_z',
    'rscn_sw_rscn_acc_received_delta_z',
    'rscn_sw_rscn_rjt_sent_delta_z',
    'rscn_rscn_sent_delta_z',
    'rscn_rscn_received_delta_z',
    'rscn_rscn_acc_sent_delta_z',
    'rscn_rscn_acc_received_delta_z',
    'rscn_cswr_sent_delta_z',
    'rscn_cswr_received_delta_z',
    'fspf_spf_computations_delta_z',
    'fspf_tx_retransmitted_lsu_delta_z',
    'fspf_rx_error_packets_delta_z',
    'fspf_checksum_errors_delta_z',
    'fspf_tx_hello_delta_z',
    'fspf_rx_hello_delta_z',
    'fspf_tx_lsu_delta_z',
    'fspf_rx_lsu_delta_z',
    'fspf_tx_lsa_delta_z',
    'fspf_rx_lsa_delta_z',
    'fspf_nbr_state_transitions_delta_z',
    'fspf_dead_interval_expiry_delta_z',
    'fspf_lsdb_change_count_delta_z',
    'fspf_retransmit_count_delta_z',
    'fcdomain_disruptive_reconfigs_delta_z',
    'fcdomain_non_disruptive_reconfigs_delta_z',
    'fcdomain_principal_switch_selections_delta_z',
    'zone_rscn_sent_delta_z',
    'zone_change_rejects_recvd_delta_z',
    'zone_merge_requests_recvd_delta_z',
    'zone_merge_requests_sent_delta_z',
    'zone_merge_rejects_recvd_delta_z',
    'zone_merge_rejects_sent_delta_z',
    'intf_ctr_input_frames_delta_z',
    'intf_ctr_output_frames_delta_z',
    'intf_ctr_input_bytes_delta_z',
    'intf_ctr_output_bytes_delta_z',
    'intf_ctr_input_errors_delta_z',
    'intf_ctr_crc_fcs_delta_z',
    'intf_ctr_output_discards_delta_z',
    'intf_ctr_output_errors_delta_z',
    'intf_ctr_zone_drops_delta_z',
    'intf_ctr_fib_drops_delta_z',
    'intf_ctr_timeout_discards_delta_z',
    'intf_ctr_credit_loss_delta_z',
    'intf_ctr_link_failures_delta_z',
    'intf_ctr_sync_losses_delta_z',
    'intf_ctr_signal_losses_delta_z',
    'intf_ctr_input_ols_delta_z',
    'intf_ctr_output_ols_delta_z',
    'fc2_total_txpkts_delta_z',
    'fc2_total_rxpkts_delta_z',
    'fc2_total_txdrop_delta_z',
    'fc2_total_rxdrop_delta_z',
    'fc2_total_txerr_delta_z',
    'fc2_very_bad_frames_rx_delta_z',
    'fc2_drop_total_txdrop_delta_z',
    'fc2_drop_total_rxdrop_delta_z',
    'fc2_drop_total_txerr_delta_z',
    'fspf_spf_rate_5m_z',
    'fspf_error_rate_5m_z',
    'rscn_total_sent_rate_5m_z',
    'zone_reject_rate_5m_z',
    'fcns_reject_rate_5m_z',
    'flogi_change_3poll_z',
    'fspf_spf_sustained_3poll_z',
    'fcdomain_instability_5m_z',
    'flogi_churn_rate_5m_z',
    'fcns_flogi_delta_z',
    'fspf_adjacency_instability_5m_z',
    'fspf_dead_interval_rate_5m_z',
    'fspf_lsdb_change_rate_5m_z',
    'fcns_dereg_rate_5m_z',
    'zone_merge_activity_5m_z',
    'intf_error_rate_5m_z',
    'link_flap_rate_5m_z',
    'fc2_drop_rate_5m_z',
    'log_error_burst_5m_z',
    'sfp_rx_degraded_3poll_z',
    'fcdomain_state_stable_z',
    'zone_default_permit_z',
    'zone_active_db_available_z',
    'zone_mode_enhanced_z',
    'zone_distribute_full_z',
    'zone_full_db_bytes_z',
    'zone_active_db_bytes_z',
    'zone_full_db_zones_z',
    'zone_active_db_zones_z',
    'zone_full_db_zonesets_z',
    'zone_merge_status_ok_z',
    'zone_distribution_ok_z',
    'fc2_vsan_total_z',
    'acct_distinct_users_z',
    'acct_distinct_sources_z',
    'env_fan_total_z',
    'env_fan_ok_z',
    'env_fan_absent_z',
    'env_fan_all_ok_z',
    'env_psu_total_z',
    'env_psu_ok_z',
    'env_psu_absent_z',
    'env_power_capacity_w_z',
    'env_power_allocated_w_z',
    'env_power_available_w_z',
    'env_power_redundancy_ok_z',
]

# ---------- Logistic regression coefficients (same order as FEATURES) ----------
INTERCEPT = 1.5944554736376597
COEFFICIENTS = [
    -0.2975009858311617,  # flogi_total_z
    -0.4104143167312049,  # flogi_distinct_port_names_z
    -0.266069571434472,  # flogi_distinct_node_names_z
    -0.3147919494301767,  # fcns_total_entries_z
    0.0,  # rscn_scr_entries_z
    -0.0127661185439754,  # fspf_operational_up_z
    0.0,  # fspf_lsr_count_z
    0.8438427217896594,  # fspf_lsr_maxage_z
    0.0,  # fcdomain_free_fcids_z
    0.0,  # fcdomain_assigned_fcids_z
    0.0,  # fcdomain_reserved_fcids_z
    0.668284112710191,  # sma_total_events_z
    -0.4169297856077853,  # sma_alarm_events_z
    0.0648783280218594,  # sma_warning_events_z
    0.0,  # sma_falling_events_z
    0.3852077952874826,  # sma_distinct_counters_z
    0.4542663734492127,  # sma_distinct_entities_z
    0.2817831001183025,  # sma_policy_with_events_z
    0.0,  # intf_brief_total_ports_z
    0.0,  # intf_brief_up_ports_z
    0.0,  # intf_brief_used_port_count_z
    1.0086963668149767,  # intf_brief_port_utilization_pct_z
    0.2100797549834407,  # intf_brief_error_state_count_z
    0.0,  # intf_brief_mode_F_z
    0.0,  # intf_brief_mode_TE_z
    0.0,  # intf_brief_status_up_z
    0.0,  # intf_brief_status_trunking_z
    0.1496545206407082,  # intf_brief_status_down_z
    0.0,  # intf_brief_status_sfpAbsent_z
    0.2100797549834407,  # intf_brief_status_init_z
    0.0,  # fc2_port_total_z
    0.0,  # fc2_port_up_z
    0.0945460745623582,  # fc2_port_down_z
    0.0,  # fc2_flogi_entry_count_z
    0.0,  # fc2_flogi_distinct_vsans_z
    0.4298698080328078,  # intf_bb_tx_credit_z
    0.4709328466810186,  # intf_bb_rx_credit_z
    0.3388964002540855,  # intf_bb_rx_remaining_z
    0.3701137139825263,  # intf_bb_tx_remaining_z
    0.3882109525097714,  # sfp_present_z
    -0.2208493259946971,  # sfp_rx_power_dBm_z
    0.043220720198764,  # sfp_tx_power_dBm_z
    0.405859348817289,  # sfp_temperature_C_z
    0.4735323211112407,  # sfp_voltage_V_z
    1.0219734415776578,  # sfp_current_mA_z
    0.4523286264890125,  # sfp_rx_power_margin_dBm_z
    0.1598218294500528,  # sfp_tx_fault_count_z
    0.0,  # env_sensor_count_z
    0.0,  # env_sensor_ok_count_z
    0.1806151245676861,  # env_inlet_temp_max_z
    0.1727178230835435,  # env_outlet_temp_max_z
    0.1895541852047815,  # env_asic_temp_max_z
    0.181747317875319,  # env_cpu_temp_z
    0.224649915245342,  # env_temp_minor_margin_min_z
    0.2281222342538836,  # log_total_lines_z
    0.5647995188787786,  # log_severity_1_alert_z
    0.3032472251559386,  # log_severity_2_critical_z
    0.5273464304839062,  # log_severity_3_error_z
    0.5495058391342076,  # log_severity_4_warning_z
    0.0974049422216875,  # log_fc2_events_z
    0.1489110541008675,  # log_zone_events_z
    0.243511672794724,  # log_link_events_z
    0.454205982305453,  # log_fspf_events_z
    0.0,  # log_distinct_facilities_z
    0.4778366625872786,  # fcns_deregistration_requests_received_delta_z
    0.0,  # fcns_rscns_received_delta_z
    0.0,  # fcns_queries_received_delta_z
    0.0,  # fcns_rscns_sent_delta_z
    0.0,  # fcns_queries_sent_delta_z
    0.761700969419844,  # fcns_reject_responses_sent_delta_z
    0.0786164152646715,  # rscn_sw_rscn_sent_delta_z
    0.0800266483906448,  # rscn_sw_rscn_received_delta_z
    0.2036243763504958,  # rscn_sw_rscn_acc_sent_delta_z
    0.2031020289951141,  # rscn_sw_rscn_acc_received_delta_z
    -0.0059952360402561,  # rscn_sw_rscn_rjt_sent_delta_z
    0.2321519039248083,  # rscn_rscn_sent_delta_z
    0.2038863865831039,  # rscn_rscn_received_delta_z
    0.1556342898483416,  # rscn_rscn_acc_sent_delta_z
    0.1593473206994752,  # rscn_rscn_acc_received_delta_z
    0.0242271434019175,  # rscn_cswr_sent_delta_z
    0.0077204663503404,  # rscn_cswr_received_delta_z
    0.3734110527969257,  # fspf_spf_computations_delta_z
    0.44691561300694,  # fspf_tx_retransmitted_lsu_delta_z
    0.2659738070832219,  # fspf_rx_error_packets_delta_z
    0.1971902741768945,  # fspf_checksum_errors_delta_z
    0.0568867532584239,  # fspf_tx_hello_delta_z
    0.0223942745345242,  # fspf_rx_hello_delta_z
    -0.0171108863136732,  # fspf_tx_lsu_delta_z
    -0.0618697677140652,  # fspf_rx_lsu_delta_z
    -0.0618697677140652,  # fspf_tx_lsa_delta_z
    -0.0171108863136732,  # fspf_rx_lsa_delta_z
    0.2687151991920087,  # fspf_nbr_state_transitions_delta_z
    0.3632166090665329,  # fspf_dead_interval_expiry_delta_z
    0.3530512289785345,  # fspf_lsdb_change_count_delta_z
    0.3957261994110965,  # fspf_retransmit_count_delta_z
    0.4753708425356048,  # fcdomain_disruptive_reconfigs_delta_z
    0.479267537280628,  # fcdomain_non_disruptive_reconfigs_delta_z
    0.6824899184543661,  # fcdomain_principal_switch_selections_delta_z
    0.1319198190410035,  # zone_rscn_sent_delta_z
    0.1378701210623817,  # zone_change_rejects_recvd_delta_z
    0.5667162058531107,  # zone_merge_requests_recvd_delta_z
    0.4803359674870458,  # zone_merge_requests_sent_delta_z
    0.3925356892178516,  # zone_merge_rejects_recvd_delta_z
    0.4939746036829247,  # zone_merge_rejects_sent_delta_z
    0.0,  # intf_ctr_input_frames_delta_z
    0.0,  # intf_ctr_output_frames_delta_z
    0.0,  # intf_ctr_input_bytes_delta_z
    0.0,  # intf_ctr_output_bytes_delta_z
    0.2072006997510952,  # intf_ctr_input_errors_delta_z
    0.1752191261619766,  # intf_ctr_crc_fcs_delta_z
    0.1634639469548851,  # intf_ctr_output_discards_delta_z
    0.1218886020658852,  # intf_ctr_output_errors_delta_z
    0.1437238112219297,  # intf_ctr_zone_drops_delta_z
    0.1832892887558726,  # intf_ctr_fib_drops_delta_z
    0.1487294218209601,  # intf_ctr_timeout_discards_delta_z
    0.2074844657299458,  # intf_ctr_credit_loss_delta_z
    0.2056770015837522,  # intf_ctr_link_failures_delta_z
    0.1145345510734258,  # intf_ctr_sync_losses_delta_z
    0.1506034943642868,  # intf_ctr_signal_losses_delta_z
    0.1352643266713836,  # intf_ctr_input_ols_delta_z
    0.0,  # intf_ctr_output_ols_delta_z
    0.0,  # fc2_total_txpkts_delta_z
    0.0,  # fc2_total_rxpkts_delta_z
    0.0909405694333805,  # fc2_total_txdrop_delta_z
    0.0565082833346295,  # fc2_total_rxdrop_delta_z
    0.07709197589612,  # fc2_total_txerr_delta_z
    0.0910748321203654,  # fc2_very_bad_frames_rx_delta_z
    0.0909405694333805,  # fc2_drop_total_txdrop_delta_z
    0.0565082833346295,  # fc2_drop_total_rxdrop_delta_z
    0.07709197589612,  # fc2_drop_total_txerr_delta_z
    0.1784944032694918,  # fspf_spf_rate_5m_z
    0.2704659601588633,  # fspf_error_rate_5m_z
    0.0749518228277425,  # rscn_total_sent_rate_5m_z
    0.2340750523904395,  # zone_reject_rate_5m_z
    0.4684671616368998,  # fcns_reject_rate_5m_z
    -0.2975009858311618,  # flogi_change_3poll_z
    -0.0192732845387611,  # fspf_spf_sustained_3poll_z
    0.2697345119358125,  # fcdomain_instability_5m_z
    0.0140947068781222,  # flogi_churn_rate_5m_z
    0.0,  # fcns_flogi_delta_z
    0.1163833482674696,  # fspf_adjacency_instability_5m_z
    0.1662960713456145,  # fspf_dead_interval_rate_5m_z
    0.1498013764081597,  # fspf_lsdb_change_rate_5m_z
    0.2429409756652011,  # fcns_dereg_rate_5m_z
    0.0353405454643929,  # zone_merge_activity_5m_z
    0.1081113860281922,  # intf_error_rate_5m_z
    0.1409546251070169,  # link_flap_rate_5m_z
    0.0813809580397375,  # fc2_drop_rate_5m_z
    0.2299865411281882,  # log_error_burst_5m_z
    0.2071527369350168,  # sfp_rx_degraded_3poll_z
    -0.202822645359594,  # fcdomain_state_stable_z
    0.0,  # zone_default_permit_z
    -0.2110585918375641,  # zone_active_db_available_z
    0.0,  # zone_mode_enhanced_z
    0.0,  # zone_distribute_full_z
    0.0,  # zone_full_db_bytes_z
    0.0,  # zone_active_db_bytes_z
    0.0,  # zone_full_db_zones_z
    0.0,  # zone_active_db_zones_z
    0.0,  # zone_full_db_zonesets_z
    0.0,  # zone_merge_status_ok_z
    0.0,  # zone_distribution_ok_z
    0.0,  # fc2_vsan_total_z
    0.0,  # acct_distinct_users_z
    0.0,  # acct_distinct_sources_z
    0.0,  # env_fan_total_z
    0.0,  # env_fan_ok_z
    0.0,  # env_fan_absent_z
    0.0,  # env_fan_all_ok_z
    0.0,  # env_psu_total_z
    0.0,  # env_psu_ok_z
    0.0,  # env_psu_absent_z
    0.0,  # env_power_capacity_w_z
    0.0,  # env_power_allocated_w_z
    0.0,  # env_power_available_w_z
    0.0,  # env_power_redundancy_ok_z
]

# ---------- Isotonic calibration breakpoints ----------
# Piecewise-linear map:  sigmoid(logit) -> calibrated P(abnormal)
CALIB_X = [0.014566187336802974, 0.03647435573285229, 0.16488091129858876, 1.0]
CALIB_Y = [0.0, 0.0, 1.0, 1.0]

# ---------- Fleet-wide fallback normalization params ----------
# Keys are the RAW feature names (without _z suffix).
# At inference, z = (raw - mean) / std   (std clamped to 1e-9 to avoid div-by-zero).
NORM_PARAMS = {
    'acct_distinct_sources': {"mean":  0.0, "std":  1.0},
    'acct_distinct_users': {"mean":  0.0, "std":  1.0},
    'env_asic_temp_max': {"mean":  1.952861, "std":  10.875815},
    'env_cpu_temp': {"mean":  1.779599, "std":  9.924288},
    'env_fan_absent': {"mean":  0.0, "std":  1.0},
    'env_fan_all_ok': {"mean":  0.0, "std":  1.0},
    'env_fan_ok': {"mean":  0.0, "std":  1.0},
    'env_fan_total': {"mean":  0.0, "std":  1.0},
    'env_inlet_temp_max': {"mean":  1.293068, "std":  7.239629},
    'env_outlet_temp_max': {"mean":  1.637487, "std":  9.223},
    'env_power_allocated_w': {"mean":  0.0, "std":  1.0},
    'env_power_available_w': {"mean":  0.0, "std":  1.0},
    'env_power_capacity_w': {"mean":  0.0, "std":  1.0},
    'env_power_redundancy_ok': {"mean":  0.0, "std":  1.0},
    'env_psu_absent': {"mean":  0.0, "std":  1.0},
    'env_psu_ok': {"mean":  0.0, "std":  1.0},
    'env_psu_total': {"mean":  0.0, "std":  1.0},
    'env_sensor_count': {"mean":  0.0, "std":  1.0},
    'env_sensor_ok_count': {"mean":  0.0, "std":  1.0},
    'env_temp_minor_margin_min': {"mean":  0.243115, "std":  1.622515},
    'fc2_drop_rate_5m': {"mean":  183.291501, "std":  1498.915652},
    'fc2_drop_total_rxdrop_delta': {"mean":  25.284763, "std":  198.167071},
    'fc2_drop_total_txdrop_delta': {"mean":  41.193655, "std":  350.583775},
    'fc2_drop_total_txerr_delta': {"mean":  6.627701, "std":  53.697565},
    'fc2_flogi_distinct_vsans': {"mean":  0.0, "std":  1.0},
    'fc2_flogi_entry_count': {"mean":  0.0, "std":  1.0},
    'fc2_port_down': {"mean":  0.021368, "std":  0.144641},
    'fc2_port_total': {"mean":  0.0, "std":  1.0},
    'fc2_port_up': {"mean":  0.0, "std":  1.0},
    'fc2_total_rxdrop_delta': {"mean":  25.284763, "std":  198.167071},
    'fc2_total_rxpkts_delta': {"mean":  0.0, "std":  1.0},
    'fc2_total_txdrop_delta': {"mean":  41.193655, "std":  350.583775},
    'fc2_total_txerr_delta': {"mean":  6.627701, "std":  53.697565},
    'fc2_total_txpkts_delta': {"mean":  0.0, "std":  1.0},
    'fc2_very_bad_frames_rx_delta': {"mean":  0.725561, "std":  5.956685},
    'fc2_vsan_total': {"mean":  0.0, "std":  1.0},
    'fcdomain_assigned_fcids': {"mean":  9.340931, "std":  3.769437},
    'fcdomain_disruptive_reconfigs_delta': {"mean":  0.168176, "std":  0.873975},
    'fcdomain_free_fcids': {"mean":  153156.94207, "std":  123691.087412},
    'fcdomain_instability_5m': {"mean":  0.604186, "std":  3.355179},
    'fcdomain_non_disruptive_reconfigs_delta': {"mean":  0.097279, "std":  0.680782},
    'fcdomain_principal_switch_selections_delta': {"mean":  0.066904, "std":  0.430331},
    'fcdomain_reserved_fcids': {"mean":  2.337132, "std":  1.887405},
    'fcdomain_state_stable': {"mean":  0.983381, "std":  0.12787},
    'fcns_dereg_rate_5m': {"mean":  2.305127, "std":  12.657196},
    'fcns_deregistration_requests_received_delta': {"mean":  0.895091, "std":  4.683818},
    'fcns_flogi_delta': {"mean":  1.0, "std":  1.414549},
    'fcns_queries_received_delta': {"mean":  0.0, "std":  1.0},
    'fcns_queries_sent_delta': {"mean":  0.0, "std":  1.0},
    'fcns_reject_rate_5m': {"mean":  4.774138, "std":  25.560126},
    'fcns_reject_responses_sent_delta': {"mean":  1.877074, "std":  9.697367},
    'fcns_rscns_received_delta': {"mean":  0.0, "std":  1.0},
    'fcns_rscns_sent_delta': {"mean":  0.0, "std":  1.0},
    'fcns_total_entries': {"mean":  2.309193, "std":  2.609478},
    'flogi_change_3poll': {"mean":  -0.04321, "std":  0.251426},
    'flogi_churn_rate_5m': {"mean":  0.017569, "std":  0.154658},
    'flogi_distinct_node_names': {"mean":  0.977683, "std":  0.817258},
    'flogi_distinct_port_names': {"mean":  1.302944, "std":  1.24078},
    'flogi_total': {"mean":  1.291073, "std":  1.233455},
    'fspf_adjacency_instability_5m': {"mean":  0.559967, "std":  3.28315},
    'fspf_checksum_errors_delta': {"mean":  0.037044, "std":  0.311723},
    'fspf_dead_interval_expiry_delta': {"mean":  0.105208, "std":  0.611531},
    'fspf_dead_interval_rate_5m': {"mean":  0.272449, "std":  1.615478},
    'fspf_error_rate_5m': {"mean":  0.983415, "std":  6.212685},
    'fspf_lsdb_change_count_delta': {"mean":  0.719507, "std":  3.987805},
    'fspf_lsdb_change_rate_5m': {"mean":  1.851537, "std":  10.6973},
    'fspf_lsr_count': {"mean":  3.002849, "std":  1.415554},
    'fspf_lsr_maxage': {"mean":  0.338161, "std":  0.467688},
    'fspf_nbr_state_transitions_delta': {"mean":  0.225164, "std":  1.256599},
    'fspf_operational_up': {"mean":  0.980532, "std":  0.138196},
    'fspf_retransmit_count_delta': {"mean":  0.114279, "std":  1.087857},
    'fspf_rx_error_packets_delta': {"mean":  0.275715, "std":  1.310402},
    'fspf_rx_hello_delta': {"mean":  5.988129, "std":  4.913538},
    'fspf_rx_lsa_delta': {"mean":  0.044634, "std":  0.206549},
    'fspf_rx_lsu_delta': {"mean":  0.045584, "std":  0.208631},
    'fspf_spf_computations_delta': {"mean":  1.414228, "std":  6.425469},
    'fspf_spf_rate_5m': {"mean":  3.629715, "std":  17.707778},
    'fspf_spf_sustained_3poll': {"mean":  0.039886, "std":  0.195738},
    'fspf_tx_hello_delta': {"mean":  5.981481, "std":  4.904033},
    'fspf_tx_lsa_delta': {"mean":  0.045584, "std":  0.208631},
    'fspf_tx_lsu_delta': {"mean":  0.044634, "std":  0.206549},
    'fspf_tx_retransmitted_lsu_delta': {"mean":  0.260109, "std":  1.56027},
    'intf_bb_rx_credit': {"mean":  0.162393, "std":  0.840897},
    'intf_bb_rx_remaining': {"mean":  0.571225, "std":  3.04829},
    'intf_bb_tx_credit': {"mean":  0.145299, "std":  0.77169},
    'intf_bb_tx_remaining': {"mean":  0.354226, "std":  1.901087},
    'intf_brief_error_state_count': {"mean":  0.018044, "std":  0.133141},
    'intf_brief_mode_F': {"mean":  0.0, "std":  1.0},
    'intf_brief_mode_TE': {"mean":  0.0, "std":  1.0},
    'intf_brief_port_utilization_pct': {"mean":  0.010344, "std":  0.034145},
    'intf_brief_status_down': {"mean":  0.006648, "std":  0.081281},
    'intf_brief_status_init': {"mean":  0.018044, "std":  0.133141},
    'intf_brief_status_sfpAbsent': {"mean":  0.0, "std":  1.0},
    'intf_brief_status_trunking': {"mean":  0.0, "std":  1.0},
    'intf_brief_status_up': {"mean":  0.0, "std":  1.0},
    'intf_brief_total_ports': {"mean":  0.0, "std":  1.0},
    'intf_brief_up_ports': {"mean":  0.0, "std":  1.0},
    'intf_brief_used_port_count': {"mean":  0.0, "std":  1.0},
    'intf_ctr_crc_fcs_delta': {"mean":  23.447061, "std":  142.857566},
    'intf_ctr_credit_loss_delta': {"mean":  0.09401, "std":  0.690169},
    'intf_ctr_fib_drops_delta': {"mean":  0.321485, "std":  2.300251},
    'intf_ctr_input_bytes_delta': {"mean":  0.0, "std":  1.0},
    'intf_ctr_input_errors_delta': {"mean":  6.375606, "std":  37.299071},
    'intf_ctr_input_frames_delta': {"mean":  0.0, "std":  1.0},
    'intf_ctr_input_ols_delta': {"mean":  2.153886, "std":  15.276863},
    'intf_ctr_link_failures_delta': {"mean":  0.650788, "std":  3.671734},
    'intf_ctr_output_bytes_delta': {"mean":  0.0, "std":  1.0},
    'intf_ctr_output_discards_delta': {"mean":  0.530756, "std":  3.725536},
    'intf_ctr_output_errors_delta': {"mean":  1.079518, "std":  7.903118},
    'intf_ctr_output_frames_delta': {"mean":  0.0, "std":  1.0},
    'intf_ctr_output_ols_delta': {"mean":  0.0, "std":  1.0},
    'intf_ctr_signal_losses_delta': {"mean":  0.14704, "std":  1.06393},
    'intf_ctr_sync_losses_delta': {"mean":  0.226333, "std":  1.577144},
    'intf_ctr_timeout_discards_delta': {"mean":  0.558722, "std":  4.029782},
    'intf_ctr_zone_drops_delta': {"mean":  0.180669, "std":  1.405577},
    'intf_error_rate_5m': {"mean":  73.94388, "std":  446.671248},
    'link_flap_rate_5m': {"mean":  2.507167, "std":  13.77881},
    'log_distinct_facilities': {"mean":  0.0, "std":  1.0},
    'log_error_burst_5m': {"mean":  1.691178, "std":  8.776775},
    'log_fc2_events': {"mean":  0.375119, "std":  3.007959},
    'log_fspf_events': {"mean":  0.201804, "std":  1.500156},
    'log_link_events': {"mean":  0.928775, "std":  4.698174},
    'log_severity_1_alert': {"mean":  0.033739, "std":  0.284741},
    'log_severity_2_critical': {"mean":  0.201039, "std":  0.910535},
    'log_severity_3_error': {"mean":  0.849082, "std":  3.194342},
    'log_severity_4_warning': {"mean":  0.607312, "std":  2.439797},
    'log_total_lines': {"mean":  9.1434, "std":  66.557334},
    'log_zone_events': {"mean":  0.265432, "std":  1.947362},
    'rscn_cswr_received_delta': {"mean":  0.182554, "std":  2.750117},
    'rscn_cswr_sent_delta': {"mean":  0.288963, "std":  4.075381},
    'rscn_rscn_acc_received_delta': {"mean":  4.200455, "std":  38.58192},
    'rscn_rscn_acc_sent_delta': {"mean":  4.865406, "std":  45.388633},
    'rscn_rscn_received_delta': {"mean":  5.141645, "std":  47.790407},
    'rscn_rscn_sent_delta': {"mean":  6.043879, "std":  54.132979},
    'rscn_scr_entries': {"mean":  0.667616, "std":  0.47118},
    'rscn_sw_rscn_acc_received_delta': {"mean":  7.773182, "std":  69.435497},
    'rscn_sw_rscn_acc_sent_delta': {"mean":  7.848556, "std":  71.601609},
    'rscn_sw_rscn_received_delta': {"mean":  30.599315, "std":  178.522447},
    'rscn_sw_rscn_rjt_sent_delta': {"mean":  0.092945, "std":  1.887142},
    'rscn_sw_rscn_sent_delta': {"mean":  41.966122, "std":  240.82146},
    'rscn_total_sent_rate_5m': {"mean":  125.347184, "std":  711.207016},
    'sfp_current_mA': {"mean":  0.016074, "std":  0.043092},
    'sfp_present': {"mean":  0.023267, "std":  0.150786},
    'sfp_rx_degraded_3poll': {"mean":  0.01377, "std":  0.116563},
    'sfp_rx_power_dBm': {"mean":  -0.140573, "std":  1.044928},
    'sfp_rx_power_margin_dBm': {"mean":  0.208474, "std":  1.417175},
    'sfp_temperature_C': {"mean":  0.131028, "std":  0.953891},
    'sfp_tx_fault_count': {"mean":  0.023742, "std":  0.239569},
    'sfp_tx_power_dBm': {"mean":  -0.004875, "std":  0.082713},
    'sfp_voltage_V': {"mean":  6.2e-05, "std":  0.01828},
    'sma_alarm_events': {"mean":  62.594388, "std":  87.710339},
    'sma_distinct_counters': {"mean":  1.077311, "std":  1.524662},
    'sma_distinct_entities': {"mean":  0.409909, "std":  0.72799},
    'sma_falling_events': {"mean":  13.333333, "std":  18.860659},
    'sma_policy_with_events': {"mean":  0.347578, "std":  0.476314},
    'sma_total_events': {"mean":  88.507213, "std":  125.381979},
    'sma_warning_events': {"mean":  4.20826, "std":  5.919947},
    'zone_active_db_available': {"mean":  0.325261, "std":  0.468584},
    'zone_active_db_bytes': {"mean":  54.716049, "std":  44.141944},
    'zone_active_db_zones': {"mean":  1.00095, "std":  0.817271},
    'zone_change_rejects_recvd_delta': {"mean":  0.191898, "std":  1.472326},
    'zone_default_permit': {"mean":  0.334283, "std":  0.471851},
    'zone_distribute_full': {"mean":  0.334283, "std":  0.471851},
    'zone_distribution_ok': {"mean":  0.0, "std":  1.0},
    'zone_full_db_bytes': {"mean":  347.301045, "std":  315.19663},
    'zone_full_db_zones': {"mean":  0.334283, "std":  0.471851},
    'zone_full_db_zonesets': {"mean":  0.334283, "std":  0.471851},
    'zone_merge_activity_5m': {"mean":  2.905758, "std":  22.272765},
    'zone_merge_rejects_recvd_delta': {"mean":  0.753429, "std":  3.570531},
    'zone_merge_rejects_sent_delta': {"mean":  0.360762, "std":  2.029996},
    'zone_merge_requests_recvd_delta': {"mean":  0.709883, "std":  3.933116},
    'zone_merge_requests_sent_delta': {"mean":  0.211779, "std":  1.688874},
    'zone_merge_status_ok': {"mean":  0.0, "std":  1.0},
    'zone_mode_enhanced': {"mean":  0.334283, "std":  0.471851},
    'zone_reject_rate_5m': {"mean":  2.915497, "std":  17.754179},
    'zone_rscn_sent_delta': {"mean":  0.506104, "std":  3.823717},
}

# ---------- Raw feature name list (without trailing _z, same order as FEATURES) ----------
RAW_FEATURES = [f[:-2] if f.endswith("_z") else f for f in FEATURES]

# ========================== scoring functions ==========================

def _sigmoid(x):
    """Numerically-stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)

def _calibrate_prob(prob):
    """Piecewise-linear interpolation on isotonic calibration curve."""
    try:
        v = float(prob)
    except Exception:
        return 0.0
    if not CALIB_X or not CALIB_Y:
        return max(0.0, min(1.0, v))
    if len(CALIB_X) != len(CALIB_Y):
        return max(0.0, min(1.0, v))
    x = max(0.0, min(1.0, v))
    if x <= CALIB_X[0]:
        return float(CALIB_Y[0])
    if x >= CALIB_X[-1]:
        return float(CALIB_Y[-1])
    idx = 1
    while idx < len(CALIB_X) and x > CALIB_X[idx]:
        idx += 1
    x0 = float(CALIB_X[idx - 1])
    x1 = float(CALIB_X[idx])
    y0 = float(CALIB_Y[idx - 1])
    y1 = float(CALIB_Y[idx])
    if x1 <= x0:
        return y1
    ratio = (x - x0) / (x1 - x0)
    return y0 + ratio * (y1 - y0)


def score_raw(z_features):
    """Compute raw sigmoid probability from z-scored features."""
    logit = INTERCEPT
    for i in range(len(COEFFICIENTS)):
        try:
            logit += COEFFICIENTS[i] * float(z_features[i])
        except (IndexError, TypeError, ValueError):
            pass
    return _sigmoid(logit)


def score(z_features):
    """Full scoring pipeline: logistic regression -> sigmoid -> isotonic calibration."""
    return _calibrate_prob(score_raw(z_features))


def z_score_features(raw_dict):
    """Z-score a dict of raw feature values using NORM_PARAMS."""
    z_vals = []
    for raw_name in RAW_FEATURES:
        try:
            val = float(raw_dict.get(raw_name, 0.0))
        except Exception:
            val = 0.0
        params = NORM_PARAMS.get(raw_name)
        if params:
            mean = float(params.get("mean", 0.0))
            std = float(params.get("std", 1.0))
            if std < 1e-9:
                std = 1e-9
            z_vals.append((val - mean) / std)
        else:
            z_vals.append(val)
    return z_vals


def score_from_raw(raw_dict):
    """End-to-end: raw feature dict -> z-score -> calibrated P(abnormal)."""
    return score(z_score_features(raw_dict))
