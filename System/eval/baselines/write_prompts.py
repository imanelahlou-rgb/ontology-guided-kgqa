"""Write the exact prompts of the baselines B1 and B2 to eval/baselines/PROMPTS_baselines.md (for the article).
Also reports the size of the B2 prompt in characters (tokens are known only after a call). No API call."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rdflib  # noqa: E402

import b1_direct as b1  # noqa: E402
import b2_zero_shot_sparql as b2  # noqa: E402
import common as c  # noqa: E402

g = rdflib.Graph()
g.parse(str(c.h.OWL_PATH), format="turtle")
example = "<question>"
u2 = b2.build_user_prompt(example, g)
cls, prp = b2.schema_summary(g, c.h.PREFIXES)
md = ["# Exact prompts of the GPT-4o baselines", "",
      f"Model gpt-4o, temperature {c.TEMPERATURE}, one call per question, no example, no correction round.", "",
      "## B1, direct answer without the knowledge graph", "", f"max_tokens = {b1.MAX_TOKENS}", "",
      "System message:", "", "```text", b1.SYSTEM_PROMPT, "```", "", "User message:", "", "```text",
      b1.USER_TEMPLATE.format(question=example), "```", "",
      "Answer parsing: the text is split on ';' and on new lines; a leading 'Answer:' is removed.", "",
      "## B2, zero-shot text-to-SPARQL", "", f"max_tokens = {b2.MAX_TOKENS}", "",
      f"Schema summary: {len(cls)} class names and {len(prp)} property names (declared or used in the graph; no "
      "instances, no domain or range, no examples).", "",
      "System message:", "", "```text", b2.SYSTEM_PROMPT, "```", "", "User message (complete):", "", "```text", u2,
      "```", "", f"User message length: {len(u2)} characters.", "",
      "The generated query is executed once with rdflib on covid_inferred.ttl (the project prefixes are added when "
      "missing, as for the framework). No correction round."]
out = Path(__file__).resolve().parent / "PROMPTS_baselines.md"
out.write_text("\n".join(md) + "\n", encoding="utf-8")
print(out, len(cls), len(prp), len(u2))
