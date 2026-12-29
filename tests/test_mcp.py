import unittest
class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdio(self):
        from mcp import Client
        from eaep.mcp.client import local_stdio,read_ticket
        async with Client(local_stdio(),read_timeout_seconds=5) as client:
            self.assertEqual((await read_ticket(client,"T-10003")).status,"open")
            with self.assertRaises(Exception):await read_ticket(client,"T-OTHER")
    async def test_loopback_http(self):
        import asyncio,sys,socket
        from mcp import Client
        from eaep.mcp.client import read_ticket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        proc=await asyncio.create_subprocess_exec(sys.executable,"-m","eaep.mcp.server","--transport","streamable-http","--port",str(port),stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
        try:
            for _ in range(50):
                try:
                    r,w=await asyncio.open_connection("127.0.0.1",port);w.close();await w.wait_closed();break
                except OSError:await asyncio.sleep(.1)
            async with Client(f"http://127.0.0.1:{port}/mcp",read_timeout_seconds=5) as client:
                self.assertEqual((await read_ticket(client,"T-10003")).status,"open")
        finally:
            if proc.returncode is None:proc.terminate()
            await proc.wait()

    async def test_sdk_actual_mcp_bridge(self):
        from eaep.agents.mcp_tool import inspect_via_sdk
        from eaep.generation.demo import local_ticket
        from eaep.mcp.client import local_stdio
        view=await inspect_via_sdk(local_ticket(),local_stdio())
        self.assertEqual((view.ticket_id,view.status,view.retries),(local_ticket().ticket_id,local_ticket().status,local_ticket().retries))

    async def test_discovery_rejects_incompatible_output_schema(self):
        from unittest.mock import AsyncMock
        from types import SimpleNamespace
        from eaep.mcp.client import discover_ticket_tool
        tool=SimpleNamespace(name="get_ticket_status",input_schema={"properties":{"ticket_id":{"type":"string"}},"required":["ticket_id"]},output_schema={"type":"object","required":["ticket_id"],"properties":{"ticket_id":{"type":"string"}}})
        c=SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[tool])))
        with self.assertRaises(ValueError):await discover_ticket_tool(c)
