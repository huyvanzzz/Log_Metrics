"""Isolated continuous rate-distortion experiments; legacy packages are unchanged."""
K7 = (8, 16, 32, 64, 128, 256, 512)
SCHEMA = 'continuous-rd-v1'
EXPERIMENTS = {
    'rd_e1': ('independent_7', False, 'rd_e1', 'discrete_7'),
    'rd_e2': ('monotonic_7', False, 'rd_e2', 'discrete_7'),
    'rd_e3': ('log_logistic_2p', False, 'rd_e3', 'discrete_7'),
    'rd_e4': ('log_logistic_2p', False, 'rd_e3', 'dense_integer'),
    'rd_e5': ('independent_7', True, 'rd_e5', 'discrete_7'),
    'rd_e6': ('log_logistic_2p', True, 'rd_e6', 'discrete_7'),
    'rd_e7': ('log_logistic_2p', True, 'rd_e6', 'dense_integer'),
    'rd_c1': ('independent_7', False, 'rd_e1', 'log_k_linear'),
}
TRAIN_TYPES = ('rd_e1', 'rd_e2', 'rd_e3', 'rd_e5', 'rd_e6')
