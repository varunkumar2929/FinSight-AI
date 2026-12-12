"""Run against the actual Compose demo service, not mocks."""
import os
import time
import jwt
import httpx

def main():
    now=int(time.time())
    token=jwt.encode({'sub':'public-demo','iss':'finsight-demo','aud':'finsight-api','iat':now,'exp':now+300},os.environ['JWT_SECRET'],algorithm='HS256')
    with httpx.Client(base_url='http://localhost:8000',headers={'Authorization':'Bearer '+token},timeout=60) as client:
        assert client.get('/ready').status_code==200
        result=client.post('/v1/ask',json={'question':'What does PAY-404 indicate?'})
        result.raise_for_status()
        assert result.json()['status']=='answered',result.json()
        assert 'missing merchant settlement' in result.json()['answer']
        assert client.post('/v1/ask',json={'question':'What is BLUE_TEST?'}).json()['status']=='abstained'
        s=client.post('/v1/ask/stream',json={'question':'What does PAY-404 indicate?'})
        assert s.status_code==200 and 'event: done' in s.text
    print('Live demo smoke test passed')
if __name__=='__main__': main()
