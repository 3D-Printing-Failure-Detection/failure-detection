"""Who recommends what to do after an alarm. Every decider sees the same situation (a JSON-able
dict) and must pick one of the allowed options; it never talks to the printer itself.

To plug in a language model, pass a `complete(system, user) -> text` function, e.g. with Claude:

    import anthropic
    client = anthropic.Anthropic()
    def complete(system, user):
        msg = client.messages.create(model=MODEL, max_tokens=400, system=system,
                                     messages=[{"role": "user", "content": user}])
        return msg.content[0].text
    decider = LLMDecider(complete)

or with OpenAI, or any OpenAI-compatible local server (Ollama, llama.cpp, vLLM): see `openai_complete`.
A reply that is not valid JSON or names an option that is not allowed falls back to the next
decider (by default the rules), and the log says so. Chain them to get Claude -> local -> rules:

    LLMDecider(claude, name="claude", fallback=LLMDecider(local, name="local"))
"""
import json
import re
import time
import urllib.error
import urllib.request

SYSTEM = """You supervise a 3D printer that just raised an alarm during a print. The print is
paused (unless stated otherwise). You get the measurement, a per-feature function check of the
finished part IF we simply continue, possibly a correction (new remaining layers that start on the
measured shape and return to the original) with its own function check, the filament cost, and the
allowed actions.
Goal: finish parts that still do their job even if they look different; stop parts that will not
work, since every further layer wastes filament. A cosmetic deviation alone is never a reason to
stop. Prefer continuing over correcting when both keep every feature working (correcting replaces
the print job, which is riskier). Do not invent measurements; rely on the function checks.
Reply with JSON only: {"action": "<one allowed action id>", "reason": "<one or two sentences>"}"""


class RuleDecider:
    name = "rules"

    def decide(self, situation: dict, options: list) -> dict:
        ids = {o["id"] for o in options}
        go_on = "resume" if "resume" in ids else "continue"
        o = situation["observation"]
        if o["label"] == "detach":
            return dict(action="stop", reason="the part has come off the bed: nothing to build on",
                        source=self.name)
        if o["label"] == "shift":
            return dict(action="stop", reason="the layers have shifted sideways: what is printed next no longer "
                        "sits on the part", source=self.name)
        if o.get("grown"):
            return dict(action="stop", reason=f"the {o['label'].replace('_', ' ')} keeps getting bigger after it was "
                        "accepted", source=self.name)
        report = situation["function_if_continue"]
        if report["continue_ok"]:
            reason = ("every functional feature still passes if we continue; the deviation is cosmetic"
                      if o["label"] in ("dent test", "resume test") else
                      f"a {o['label'].replace('_', ' ')} is starting but the camera cannot see the shape well enough "
                      "to say the part fails; keep printing and stop if it grows")
            return dict(action=go_on, reason=reason, source=self.name)
        bad = "; ".join(f"{f['feature']}: {f['detail']}" for f in report["features"] if not f["ok"])
        if "correct" in ids:
            fade = situation["correction"]["fade_layers"]
            back = f"returns to the original shape over {fade} layers" if fade else "keeps the new shape"
            return dict(action="correct", reason=f"continuing would fail ({bad}); the correction starts on "
                        f"the measured shape, {back}, and every feature passes", source=self.name)
        return dict(action="stop", reason="the finished part would fail and no correction passes: " + bad,
                    source=self.name)


def parse_reply(text: str) -> dict:
    """The JSON object in a model reply. Reasoning models (Qwen3, DeepSeek-R1) may emit a
    <think>...</think> block first, which can itself contain braces: drop it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def openai_complete(endpoint="http://127.0.0.1:11434", model="qwen3:1.7b", timeout=120, api_key=None, usage=None):
    """complete(system, user) for an OpenAI-compatible chat server: a local one (Ollama's default
    port is 11434) or OpenAI itself (endpoint https://api.openai.com with api_key). Deterministic,
    JSON-only replies; Qwen3's thinking is switched off with /no_think. Models that only accept
    the default temperature (e.g. gpt-5*) are retried without it. `usage` (agent/usage.Usage)
    counts every call's tokens and cost under its `label`."""
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def post(body):
        req = urllib.request.Request(url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def complete(system, user, label=None):
        if model.lower().startswith("qwen3"):
            user = user + "\n/no_think"
        body = dict(model=model, temperature=0, response_format=dict(type="json_object"),
                    messages=[dict(role="system", content=system), dict(role="user", content=user)])
        t0 = time.time()
        try:
            out = post(body)
        except urllib.error.HTTPError as e:
            if e.code != 400 or "temperature" not in e.read().decode(errors="replace"):
                raise
            body.pop("temperature")
            out = post(body)
        u = out.get("usage") or {}
        if usage is not None:
            usage.record(model, label, u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                         round(time.time() - t0, 2))
        return out["choices"][0]["message"]["content"]
    complete.counts_usage = True
    return complete


class LLMDecider:
    """A language model recommends; the fallback (rules, or another model) stands in whenever
    its reply is unusable."""

    def __init__(self, complete, fallback=None, system=SYSTEM, name="llm"):
        from .usage import labelled
        self.complete, self.fallback, self.system, self.name = (labelled(complete, "decide"), fallback or RuleDecider(),
                                                                system, name)
        self.transcript = []

    def decide(self, situation: dict, options: list) -> dict:
        user = json.dumps(dict(situation=situation, allowed_actions=options), indent=1, default=str)
        rec = dict(decider=self.name, prompt=user)
        t0 = time.time()
        try:
            reply = self.complete(self.system, user)
            rec["reply"] = reply
            ans = parse_reply(reply)
            if ans.get("action") not in {o["id"] for o in options}:
                raise ValueError(f"reply did not choose an allowed action: {reply[:200]!r}")
            out = dict(action=ans["action"], reason=str(ans.get("reason", "")), source=self.name)
        except Exception as e:              # bad reply, no key, server down... -> next decider, visibly
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            out = self.fallback.decide(situation, options)
            out["reason"] += f" ({self.name} unavailable or invalid: {type(e).__name__})"
            out["source"] = f"{self.name}->{out['source']}"
        rec["latency_s"] = round(time.time() - t0, 2)
        rec["decision"] = out
        self.transcript.append(rec)
        return out

    @property
    def full_transcript(self):
        """This decider's records plus those of any LLM fallback behind it."""
        return self.transcript + getattr(self.fallback, "full_transcript", [])


def ambiguity(situation: dict, options: list) -> list:
    """Why the checks alone do not settle the decision (empty = they do, and the rules' answer stands).

    The rules are a function of the verifiers' output: resume if the part passes, correct if a correction
    passes, else stop. Where the verifiers are trustworthy that answer is the right one, and a language model
    can only agree (it did, on all 150 benchmark prints). It is worth asking only where their inputs are
    shaky or the options trade something off:
      - the camera evidence is weak (changed area close to the detection threshold), or the detector and
        the fit disagree on whether anything changed at all;
      - a check passes or fails by a small margin (capacity, overhang);
      - the only passing correction is far from the design (low fidelity), so "stop" is a real alternative."""
    why = []
    o = situation.get("observation") or {}
    ev = (o.get("evidence") or {}).get("detector") or ""
    if "close to the threshold" in ev:
        why.append("camera evidence close to the detection threshold")
    d = o.get("described") or ""
    det_none = "side view): none" in d
    fit_none = "fit: no change" in d
    if "fit" in d and det_none != fit_none:
        why.append("detector and fit disagree on whether anything changed")
    for f in (situation.get("function_if_continue") or {}).get("features", []):
        m = f.get("metrics") or {}
        if m.get("max_overhang_mm2") is not None and 0.7 * 6 <= m["max_overhang_mm2"] <= 1.3 * 6:
            why.append(f"overhang {m['max_overhang_mm2']:.1f} mm2 is close to the 6 mm2 limit")
        if m.get("leak_mm2") is not None and 0 < m["leak_mm2"] < 1.0:
            why.append(f"leak area {m['leak_mm2']:.2f} mm2 is marginal")
    corr = situation.get("correction") or {}
    if corr and (corr.get("fidelity") or 1) < 0.85:
        why.append(f"the correction keeps only {corr['fidelity']:.0%} of the design")
    return why


class CascadeDecider:
    """Selective escalation (a model cascade: FrugalGPT, Chen et al. 2023; AutoMix, Aggarwal et al. 2023;
    "ask for help when uncertain": KnowNo, Ren et al. 2023): the rules decide when the verifiers settle
    the question, the language model is called only when `ambiguity` finds a reason. Every decision
    records which tier made it and why."""

    def __init__(self, llm, rule=None, escalate=ambiguity, name=None):
        self.llm, self.rule, self.escalate = llm, rule or RuleDecider(), escalate
        self.name = name or f"cascade({getattr(llm, 'name', 'llm')})"
        self.transcript = []

    def decide(self, situation: dict, options: list) -> dict:
        why = self.escalate(situation, options)
        if why:
            out = self.llm.decide(situation, options)
            out["escalated"] = why
        else:
            out = self.rule.decide(situation, options)
            out["escalated"] = []
            out["source"] = f"{out['source']} (no escalation)"
        self.transcript.append(dict(escalated=why, decision=out))
        return out

    @property
    def complete(self):
        return self.llm.complete

    @property
    def full_transcript(self):
        return getattr(self.llm, "full_transcript", [])
