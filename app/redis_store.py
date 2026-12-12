import hashlib
import json
import os

# Atomic counter and expiry. A first-request-anchored 60-second window.
RATE_SCRIPT = '''local n = redis.call('INCR', KEYS[1])
if n == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return n'''

class RedisStore:
    def __init__(self,url):
        from redis.asyncio import Redis
        self.client=Redis.from_url(url,decode_responses=True,socket_timeout=3,socket_connect_timeout=3)
    async def allow(self,principal,limit=10):
        # Optional high quota only for the local fictional-data demo load test.
        if os.getenv('FINSIGHT_MODE','demo')=='demo':
            limit=max(1,min(10000,int(os.getenv('DEMO_RATE_LIMIT',str(limit)))))
        key='finsight:rate:'+hashlib.sha256(principal.sub.encode()).hexdigest()
        n=await self.client.eval(RATE_SCRIPT,1,key,60)
        return n<=limit
    def key(self,principal,question,revision):
        scope=[principal.sub,principal.tenant,sorted(principal.roles),revision,question]
        return 'finsight:answer:'+hashlib.sha256(json.dumps(scope,ensure_ascii=False).encode()).hexdigest()
    async def get(self,key):
        return await self.client.get(key)
    async def set(self,key,value):
        await self.client.set(key,value,ex=120)
    async def ready(self):
        return await self.client.ping()
    async def close(self):
        await self.client.aclose()
