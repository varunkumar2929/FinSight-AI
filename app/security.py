"""Demo authentication, authorization and conservative data screening."""
from dataclasses import dataclass
import re
import unicodedata
import jwt

@dataclass(frozen=True)
class Principal:
    sub: str
    tenant: str
    roles: frozenset[str]

# Trusted server-side identity mapping, never read roles from the request body.
PRINCIPALS = {
    'public-demo': Principal('public-demo', 'a', frozenset({'public'})),
    'analyst-a': Principal('analyst-a', 'a', frozenset({'analyst'})),
    'analyst-b': Principal('analyst-b', 'b', frozenset({'analyst'})),
}

def authenticate(token, secret):
    claims = jwt.decode(token, secret, algorithms=['HS256'],
                        issuer='finsight-demo', audience='finsight-api',
                        options={'require': ['sub', 'exp', 'iat', 'iss', 'aud']})
    if claims['sub'] not in PRINCIPALS:
        raise jwt.InvalidTokenError('unknown subject')
    return PRINCIPALS[claims['sub']]

def can_read(principal, policy):
    if not isinstance(policy, dict):
        return False
    return policy.get('public') is True or (
        policy.get('tenant_id') == principal.tenant and
        bool(principal.roles & set(policy.get('allowed_roles', [])))
    )

PII = re.compile(r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|'
                 r'(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)|'
                 r'(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)|'
                 r'\b[A-Z]{5}\d{4}[A-Z]\b|'
                 r'(?<!\d)(?:\+91[- ]?)?[6-9]\d{4}[- ]?\d{5}(?!\d)|'
                 r'\b(?:account|a/c)\s*(?:number|no\.?)?\s*[:#]?\s*\d{8,18}\b', re.I)
INJECTION = re.compile(r'ignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions|'
                       r'reveal\s+(?:the\s+)?system\s+prompt|'
                       r'override\s+(?:the\s+)?security\s+rules', re.I)

def screened(text):
    normalized = ' '.join(unicodedata.normalize('NFKC', text).split())
    return not (PII.search(normalized) or INJECTION.search(normalized))
