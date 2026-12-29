import time
class MemoryCache:
    def __init__(self,ttl=60):self.values={};self.ttl=ttl
    async def get(self,key):
        pair=self.values.get(key)
        if pair and pair[0]>time.monotonic():return pair[1]
        self.values.pop(key,None)
    async def put(self,key,value):self.values[key]=(time.monotonic()+self.ttl,value)
    async def close(self):self.values.clear()
class RedisCache:
    def __init__(self,url,ttl=60):
        from redis.asyncio import Redis
        self.client=Redis.from_url(url,decode_responses=True,socket_connect_timeout=.5,socket_timeout=.5)
        self.ttl=ttl
    async def get(self,key):return await self.client.get(key)
    async def put(self,key,value):await self.client.set(key,value,ex=self.ttl)
    async def close(self):await self.client.aclose()
