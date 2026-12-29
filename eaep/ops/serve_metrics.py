from eaep.ops.telemetry import Telemetry
from prometheus_client import start_http_server
import time
if __name__=="__main__":
    t=Telemetry()
    start_http_server(8001,addr="127.0.0.1",registry=t.registry)
    with t.monitor_stage("worker"):pass
    print("Local metrics on port 8001")
    while True:time.sleep(10)
