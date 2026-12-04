from pathlib import Path

from studio.launcher import launch


if __name__=="__main__":
    launch(Path("work/test_15m/reframe_plan.json"),verify=True)
    print("WebView2 loaded the React Studio, decoded the proxy, completed a seek, and played video.",flush=True)
