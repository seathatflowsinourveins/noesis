"""Forbidden gateway names shared with the Promptfoo runner."""

BANNED_OMNIROUTE_COMBO_NAMES: frozenset[str] = frozenset(
    {
        "auto",
        "combo",
        "sota-workhorse-auto",
        "sota-fast-eval-auto",
        "sota-adversary-cross-family",
        "sota-embedding-auto",
    }
)

BANNED_OMNIROUTE_NAMESPACES: frozenset[str] = frozenset(
    {
        "combo",
        "auto",
        "dva",
        "aihorde",
        "cfp",
        "ddgw",
        "mmcode",
        "unc",
        "veo-free",
        "veoaifree-web",
        "oauth",
        "openrouter",
        "bedrock",
        "vertex",
        "litellm",
    }
)
