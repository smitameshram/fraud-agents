"""Module 4a. One small interface, three models behind it. Messages use the Bedrock Converse format everywhere;
GeminiLLM translates, so the agents never know which model they are talking to.

BedrockLLM   - Amazon Nova through the Converse API.
GeminiLLM    - Google Gemini through its official library.
ScriptedLLM  - a stand-in with hard-coded judgement. It is free, instant and repeatable, so tests and CI can
               exercise the whole pipeline. Its accuracy says nothing about a real model. Never quote it.
"""

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

from .config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Reply:
    message: dict  # the assistant message in Converse format, appended to the history as is
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0  # everything sent, cached or not
    tokens_cached: int = 0  # the part of tokens_in that was read from the prompt cache
    tokens_out: int = 0


class LLM(Protocol):
    def converse(self, role: str, system: str, messages: list[dict], tools: list[dict], force: str | None) -> Reply: ...


class BedrockLLM:
    def __init__(self, s: Settings):
        import boto3
        from botocore.config import Config

        # Adaptive retries back off when Bedrock throttles, which new accounts hit early.
        # One connection per parallel case, so threads never wait for each other.
        cfg = Config(max_pool_connections=20, retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=90, connect_timeout=5)
        self.client = boto3.client("bedrock-runtime", region_name=s.bedrock_region, config=cfg)
        self.model_id, self.prompt_cache = s.model_id, s.prompt_cache

    def converse(self, role, system, messages, tools, force):
        if self.prompt_cache and role == "investigator":  # the only agent that sends the same start more than once
            messages = with_cache_points(messages)
        request = {
            "modelId": self.model_id, "system": [{"text": system}], "messages": messages,
            "inferenceConfig": {"maxTokens": 2000, "temperature": 0.00001},  # Nova 2 lists this as its minimum
        }
        if tools:
            choice = {"tool": {"name": force}} if force else {"auto": {}}
            request["toolConfig"] = {"tools": tools, "toolChoice": choice}
        response = self.client.converse(**request)
        message = response["output"]["message"]
        blocks = message["content"]
        usage = response["usage"]
        cached = usage.get("cacheReadInputTokens", 0)
        return Reply(
            message=message,
            text="".join(b.get("text", "") for b in blocks),
            tool_calls=[ToolCall(b["toolUse"]["toolUseId"], b["toolUse"]["name"], b["toolUse"]["input"])
                        for b in blocks if "toolUse" in b],
            # inputTokens leaves out cached tokens, so add them back or the budget would undercount.
            tokens_in=usage["inputTokens"] + cached + usage.get("cacheWriteInputTokens", 0),
            tokens_cached=cached, tokens_out=usage["outputTokens"],
        )


def with_cache_points(messages: list[dict]) -> list[dict]:
    """Mark the last two user messages. The older mark reads what the previous call stored; the newer one stores this
    call for the next. The caller's list is left alone, so marks never pile up past the limit of four."""
    users = [i for i, m in enumerate(messages) if m["role"] == "user"][-2:]
    return [{**m, "content": [*m["content"], {"cachePoint": {"type": "default"}}]} if i in users else m
            for i, m in enumerate(messages)]


class GeminiLLM:
    def __init__(self, s: Settings, transport=None):
        from google import genai
        from google.genai import types

        if not s.gemini_api_key:
            raise RuntimeError("Set GEMINI_API_KEY first. Create a key at https://aistudio.google.com/apikey")
        retry = types.HttpRetryOptions(attempts=5, initial_delay=5, max_delay=60, http_status_codes=[429, 500, 502, 503, 504])
        options = types.HttpOptions(timeout=90_000, retry_options=retry, client_args={"transport": transport} if transport else None)
        self.client, self.types, self.model = genai.Client(api_key=s.gemini_api_key, http_options=options), types, s.gemini_model
        self.gap, self.next_slot, self.lock = 60 / s.gemini_rpm, 0.0, threading.Lock()

    def _wait_for_slot(self):
        """Client-side rate limit: spacing calls out is faster than being refused and backing off."""
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_slot)
            self.next_slot = start + self.gap
        time.sleep(start - now)

    def converse(self, role, system, messages, tools, force):
        t = self.types
        config = t.GenerateContentConfig(
            system_instruction=system, max_output_tokens=4000,  # thinking tokens count towards this
            thinking_config=t.ThinkingConfig(thinking_level="LOW"),  # temperature stays at the default for Gemini 3
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True))  # our loop runs the tools, not the library
        if tools:
            config.tools = [t.Tool(function_declarations=[
                t.FunctionDeclaration(name=x["name"], description=x["description"], parameters_json_schema=x["inputSchema"]["json"])
                for x in (tool["toolSpec"] for tool in tools)])]
            calling = {"mode": "ANY", "allowed_function_names": [force]} if force else {"mode": "AUTO"}
            config.tool_config = t.ToolConfig(function_calling_config=t.FunctionCallingConfig(**calling))
        self._wait_for_slot()
        response = self.client.models.generate_content(model=self.model, contents=self._contents(messages), config=config)
        content = response.candidates[0].content if response.candidates else None
        parts = (content.parts if content else None) or []
        calls = [ToolCall(p.function_call.id or f"call-{uuid.uuid4().hex[:8]}", p.function_call.name, dict(p.function_call.args or {}))
                 for p in parts if p.function_call]
        text = "".join(p.text for p in parts if p.text and not p.thought)
        blocks = [{"text": text}] if text else []
        blocks += [{"toolUse": {"toolUseId": c.id, "name": c.name, "input": c.args}} for c in calls]
        usage = response.usage_metadata
        return Reply(
            # Gemini 3 signs its tool calls and wants them back unchanged, so the original travels with our copy.
            message={"role": "assistant", "content": blocks or [{"text": "(no answer)"}], "gemini": content if parts else None},
            text=text, tool_calls=calls, tokens_in=usage.prompt_token_count or 0, tokens_cached=usage.cached_content_token_count or 0,
            tokens_out=(usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
        )

    def _contents(self, messages: list[dict]) -> list:
        t, out, names = self.types, [], {}
        for m in messages:
            names |= {b["toolUse"]["toolUseId"]: b["toolUse"]["name"] for b in m["content"] if "toolUse" in b}
            if m.get("gemini"):
                out.append(m["gemini"])
                continue
            parts = []
            for b in m["content"]:
                if "text" in b:
                    parts.append(t.Part(text=b["text"]))
                elif "toolResult" in b:
                    r = b["toolResult"]
                    call_id = r["toolUseId"]
                    parts.append(t.Part(function_response=t.FunctionResponse(
                        id=None if call_id.startswith("call-") else call_id, name=names[call_id], response=r["content"][0]["json"])))
            out.append(t.Content(role="model" if m["role"] == "assistant" else "user", parts=parts))
        return out


class ScriptedLLM:
    """fault="bad_number" makes the first draft contain a made-up figure, to show the fact checker working.
    fault="always_bad" never fixes it, to show the case being escalated to a person."""

    def __init__(self, fault: str | None = None, latency_ms: int = 0):
        self.fault, self.latency = fault, latency_ms / 1000

    def converse(self, role, system, messages, tools, force):
        time.sleep(self.latency)
        prompt = messages[0]["content"][0]["text"]
        evidence = self._evidence(messages)
        if role == "investigator":
            wanted = self._investigate(prompt, evidence)
        elif role == "reviewer":
            wanted = [("submit_review", {"approved": True, "issues": []})]
        else:
            text = "## Summary\nSee the cited findings below.\n"
            return self._reply(messages, {"text": text}, text=text)
        calls = [ToolCall(f"call-{uuid.uuid4().hex[:8]}", name, args) for name, args in wanted]
        blocks = [{"toolUse": {"toolUseId": c.id, "name": c.name, "input": c.args}} for c in calls]
        return self._reply(messages, *blocks, calls=calls)

    @staticmethod
    def _reply(messages, *blocks, text="", calls=()):
        return Reply({"role": "assistant", "content": list(blocks)}, text, list(calls),
                     tokens_in=len(str(messages)) // 4, tokens_out=len(str(blocks)) // 4)

    @staticmethod
    def _evidence(messages) -> dict:
        """Read evidence the way a model would: from the prompt and from tool results."""
        found = json.loads(re.search(r"<evidence>(.*?)</evidence>", messages[0]["content"][0]["text"], re.S).group(1))
        for m in messages[1:]:
            for block in m["content"]:
                result = block.get("toolResult", {})
                if result.get("status") == "success":
                    found |= result["content"][0]["json"]
        return found

    def _investigate(self, prompt: str, ev: dict):
        by = {e["tool"]: (eid, e["facts"]) for eid, e in ev.items()}
        alert = by["alert"][1]
        device = alert["flagged_txn"]["device"]
        plan = [("customer_baseline", {"customer_id": alert["customer_id"]}),
                ("recent_activity", {"account_id": alert["account_id"]}),
                ("trace_funds", {"account_id": alert["account_id"]})]
        if re.fullmatch(r"D\d{3}", device):
            plan.append(("device_links", {"device_id": device}))
        missing = [(name, args) for name, args in plan if name not in by]
        if missing:  # like a real model: look at the customer first, then ask for the rest together
            return missing[:1] if missing[0][0] == "customer_baseline" else missing

        (b_id, base), (r_id, recent), (t_id, trace) = (by[p[0]] for p in plan[:3])
        d_id, dev = by.get("device_links", ("", {"customer_count": 0}))
        ratio = base.get("flagged_amount_vs_median", 0)
        verdict, kind, action = "fraud", "none", "freeze_account"
        if trace["rapid_hop_count"] >= 2 and dev["customer_count"] >= 3:
            kind = "mule_network"
            claims = [(f"Money moved through {trace['rapid_hop_count']} accounts in quick succession.", t_id),
                      (f"{dev['customer_count']} customers used device {device}.", d_id)]
        elif recent["cash_deposits_45000_to_50000"] >= 3:
            kind = "structuring"
            claims = [(f"{recent['cash_deposits_45000_to_50000']} cash deposits between 45,000 and 50,000 arrived "
                       f"between {recent['from']} and {recent['to']}.", r_id)]
        elif not base.get("flagged_device_known") and not base.get("flagged_payee_known") and ratio > 5:
            kind = "account_takeover"
            claims = [(f"The payment was {ratio} times the median, from a new device to a new payee.", b_id)]
        else:
            verdict, action = "legitimate", "close_alert"
            claims = [(f"The payment was {ratio} times the median, with no sign of takeover, structuring "
                       "or fund movement.", b_id)]
        if self.fault == "always_bad" or (self.fault == "bad_number" and "<feedback>" not in prompt):
            claims.append(("The customer lost 987,654 in total.", b_id))
        return [("submit_finding", {
            "verdict": verdict, "typology": kind, "confidence": 0.9, "recommended_action": action,
            "claims": [{"text": text, "evidence_ids": [eid]} for text, eid in claims],
        })]


def make_llm(s: Settings) -> LLM:
    real = {"bedrock": BedrockLLM, "gemini": GeminiLLM}.get(s.llm_provider)
    return real(s) if real else ScriptedLLM(latency_ms=s.scripted_latency_ms)
