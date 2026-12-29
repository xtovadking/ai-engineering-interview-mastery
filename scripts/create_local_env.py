from pathlib import Path
import secrets,os
p=Path(".env")
fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,"w") as f:
    for k in ("EAEP_ADMIN_PASSWORD","EAEP_RUNTIME_PASSWORD","EAEP_LAB_TOKEN"):f.write(k+"="+secrets.token_hex(32)+chr(10))
print("Created local credentials. Do not commit .env.")
