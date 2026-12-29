import asyncio,sys
from eaep.agents.contracts import TicketView
def local_stdio():
    from mcp import StdioServerParameters
    return StdioServerParameters(command=sys.executable,args=["-m","eaep.mcp.server"])
async def discover_ticket_tool(client):
    listing=await client.list_tools()
    tools=getattr(listing,"tools",listing)
    matches=[t for t in tools if t.name=="get_ticket_status"]
    if len(matches)!=1:raise ValueError("Expected tool unavailable")
    tool=matches[0];schema=tool.input_schema
    if schema.get("properties",{}).get("ticket_id",{}).get("type")!="string" or "ticket_id" not in schema.get("required",[]):raise ValueError("Unexpected input schema")
    if set(schema.get("properties",{}))!={"ticket_id"} or set(schema.get("required",[]))!={"ticket_id"}:
        raise ValueError("Unexpected input scope")
    output=tool.output_schema
    expected={"ticket_id":"string","status":"string","retries":"integer"}
    if not isinstance(output,dict) or output.get("type")!="object" or set(output.get("required",[]))!=set(expected) or set(output.get("properties",{}))!=set(expected):
        raise ValueError("Unexpected output schema")
    properties=output["properties"]
    if any(properties[k].get("type")!=v for k,v in expected.items()) or set(properties["status"].get("enum",[]))!={"open","pending","closed"} or output.get("additionalProperties") is not False:
        raise ValueError("Unexpected output contract")
    return tool
async def read_ticket(client,ticket_id):
    await discover_ticket_tool(client)
    result=await client.call_tool("get_ticket_status",{"ticket_id":ticket_id})
    if result.is_error:raise ValueError("Tool rejected")
    view=TicketView.model_validate(result.structured_content)
    if view.ticket_id!=ticket_id:raise PermissionError("Unexpected ticket identity")
    return view
async def main():
    from mcp import Client
    async with Client(local_stdio(),read_timeout_seconds=5) as client:
        print(client.protocol_version)
        print((await discover_ticket_tool(client)).name)
        print((await read_ticket(client,"T-10003")).model_dump_json())
if __name__=="__main__":asyncio.run(main())
