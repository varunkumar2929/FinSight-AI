"""Administrator-only demo token minting. Never expose as a public endpoint."""
import os
import sys
import time
import jwt
from .security import PRINCIPALS

def main():
    sub=sys.argv[1] if len(sys.argv)>1 else 'public-demo'
    if sub not in PRINCIPALS:
        raise SystemExit('Unknown demo identity')
    secret=os.environ.get('JWT_SECRET','')
    if len(secret)<32:
        raise SystemExit('Set JWT_SECRET first')
    now=int(time.time())
    print(jwt.encode({'sub':sub,'iss':'finsight-demo','aud':'finsight-api','iat':now,'exp':now+3600},secret,algorithm='HS256'))
if __name__=='__main__':
    main()
