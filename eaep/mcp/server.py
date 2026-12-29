import argparse
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from eaep.agents.contracts import TicketView
from eaep.generation.demo import local_ticket
server=MCPServer("eaep-knowledge-tools",version="1.0.0")
authorized_ticket=local_ticket()
@server.tool(structured_output=True)
def get_ticket_status(ticket_id:str)->TicketView:
    """Fixed server-authorized synthetic ticket only; not public authentication."""
    if ticket_id!=authorized_ticket.ticket_id:raise ToolError("Ticket unavailable")
    return TicketView(ticket_id=ticket_id,status=authorized_ticket.status,retries=authorized_ticket.retries)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--transport",choices=["stdio","streamable-http"],default="stdio");p.add_argument("--port",type=int,default=8765);a=p.parse_args()
    if a.transport=="stdio":server.run(transport="stdio")
    else:server.run(transport="streamable-http",host="127.0.0.1",port=a.port)
