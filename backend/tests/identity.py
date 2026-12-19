"""A fake identity service: one Ed25519 key, its public keys (JWKS) and its tokens."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from asr.api.auth import TokenVerifier
from asr.settings import Tokens

ISSUER = "https://identity.test"
JWKS_URL = "https://identity.test/jwks"


@dataclass
class Identity:
    signer: Ed25519PrivateKey = field(default_factory=Ed25519PrivateKey.generate)
    kid: str = "key-1"
    # How many times the service fetched the keys.
    fetches: int = 0

    def jwks(self) -> dict[str, Any]:
        public = jwt.algorithms.OKPAlgorithm.to_jwk(
            self.signer.public_key(), as_dict=True
        )
        return {"keys": [{**public, "kid": self.kid, "alg": "EdDSA", "use": "sig"}]}

    def token(self, subject: UUID, *roles: str, **changes: Any) -> str:
        now = datetime.now(UTC)
        claims = {
            "iss": ISSUER,
            "aud": "asr",
            "sub": str(subject),
            "iat": now,
            "exp": now + timedelta(minutes=5),
            "roles": list(roles),
        }
        return jwt.encode(
            {**claims, **changes},
            self.signer,
            algorithm="EdDSA",
            headers={"kid": self.kid, "typ": "at+jwt"},
        )

    def headers(self, subject: UUID, *roles: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token(subject, *roles)}"}

    def serve(self, _: httpx.Request) -> httpx.Response:
        self.fetches += 1
        return httpx.Response(200, json=self.jwks())

    def verifier(
        self, client: httpx.AsyncClient, tokens: Tokens | None = None
    ) -> TokenVerifier:
        """A verifier that gets its keys from this fake, never from the network."""
        return TokenVerifier(client, JWKS_URL, ISSUER, tokens or Tokens())
