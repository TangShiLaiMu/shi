from ultralytics.nn.modules.network.global_state import global_state

# 在检测完成后调用
global_state.clear_edge_features() 