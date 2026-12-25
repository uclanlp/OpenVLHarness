"""Claude through Anthropic's Messages API: registry, request encoding, images and the agent loop.

Offline: a fixed reply queue stands in for the API. The SDK transport test runs only
where anthropic>=2.15 is installed, against an in-process mock transport.
"""
import base64
import copy
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from openvlharness.agent.agent import MainAgent
from openvlharness.contracts import CapabilityResult
from openvlharness.memory.store import MemoryStore
from openvlharness.services import claude_messages as claude
from openvlharness.services.models import AuxiliaryModel, IncompleteReply, ModelAdapter, load_profile

FIXTURE = json.loads((Path(__file__).parent / "fixtures/model_protocol/old_release.json").read_text())
IMAGE = FIXTURE["image_data_url"]
CLAUDE = ["claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-mythos-5-2", "claude-mythos-5-1",
          "claude-mythos-5", "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-6",
          "claude-sonnet-5-5", "claude-sonnet-5", "claude-haiku-5-5"]
THINKING = {"type": "thinking", "thinking": "The user asks for a count.", "signature": "c2lnbmF0dXJl"}
FALLBACK = {"type": "fallback", "from": {"model": "claude-opus-5-6"}, "to": {"model": "claude-opus-5"},
            "trigger": {"type": "refusal", "category": "cyber"}}


def iteration(kind, model, output_tokens):
    return {"type": kind, "model": model, "input_tokens": 10, "output_tokens": output_tokens,
            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


def data_url(image, kind):
    buffer = io.BytesIO()
    image.save(buffer, format=kind)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def decoded(block):
    return Image.open(io.BytesIO(base64.b64decode(block["source"]["data"])))


def reply(text="", calls=(), stop=None, usage=None):
    content = [copy.deepcopy(THINKING)]
    if text:
        content.append({"type": "text", "text": text, "citations": None})
    content += [{"type": "tool_use", "id": call_id, "name": name, "input": args} for call_id, name, args in calls]
    return {"id": "msg_fixture", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": content, "stop_reason": stop or ("tool_use" if calls else "end_turn"), "stop_details": None,
            "usage": usage or {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0,
                               "cache_creation_input_tokens": 3, "service_tier": "standard"}}


class FixedModel:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, payload):
        self.requests.append(copy.deepcopy(payload))
        if not self.replies:
            raise AssertionError("unexpected extra model request")
        return copy.deepcopy(self.replies.pop(0))


class Probe:
    name = "Probe_Tool"

    def __init__(self, handler=None):
        self.invocations, self.handler = [], handler

    def public_schema(self):
        return {"type": "function", "function": {"name": self.name, "description": "Offline perception probe",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
                               "anyOf": [{"required": ["query"]}]}}}

    def invoke(self, call, memory):
        self.invocations.append(copy.deepcopy(call))
        if self.handler:
            return self.handler(call, memory)
        ref = memory.register_image(IMAGE, provenance="tool_output:Probe_Tool")
        return CapabilityResult(ok=True, data={"image_ref": ref},
            evidence=[{"type": "text", "text": f"Inspect {ref}."}, {"type": "image_url", "image_url": {"url": IMAGE}}],
            prepared={"image_refs": [ref]}, processor_info={"status": "ok"},
            payload={"ok": True, "tool_name": call.name, "tool_call_id": call.call_id, "result": {"count": 2}, "error": None})


def agent(replies, probe=None, alias="claude-opus-5-6", **kwargs):
    fixed = FixedModel(replies)
    model = ModelAdapter({"alias": alias, "base": "https://api.anthropic.com", "max_tokens": 32000,
                          "reasoning_effort": "medium"}, requester=fixed)
    probe = probe or Probe()
    return MainAgent(model, {probe.name: probe}, MemoryStore, "fixture system", "Question: {user_query}", **kwargs), fixed, probe


class RegistryTests(unittest.TestCase):
    def test_every_claude_model_since_claude_5_shares_one_messages_contract(self):
        own = ("model_id", "fallbacks")
        reference = {k: v for k, v in load_profile("claude-opus-5-6").items() if k not in own}
        self.assertEqual((reference["adapter"], reference["prompt_bundle"], reference["final_answer"]),
                         ("messages", "openai_v1", "answer_tag_or_text"))
        for alias in CLAUDE:
            with self.subTest(alias=alias):
                profile = load_profile(alias)
                self.assertEqual(profile["model_id"], alias)
                self.assertEqual({k: v for k, v in profile.items() if k not in own}, reference)
                self.assertEqual(profile["fallbacks"], "none" if alias == "claude-haiku-5-5" else "default")

    def test_endpoint_accepts_the_api_root_v1_or_full_path(self):
        for base in ("https://api.anthropic.com", "https://api.anthropic.com/", "https://api.anthropic.com/v1",
                     "https://api.anthropic.com/v1/messages"):
            with self.subTest(base=base):
                adapter = ModelAdapter({"alias": "claude-sonnet-5-6", "base": base})
                self.assertEqual((adapter.endpoint, adapter.sdk_base),
                                 ("https://api.anthropic.com/v1/messages", "https://api.anthropic.com"))
        with self.assertRaisesRegex(ValueError, "does not match"):
            ModelAdapter({"alias": "claude-sonnet-5-6", "base": "https://api.anthropic.com/v1/chat/completions"})

    def test_effort_levels_and_rejected_options(self):
        for effort in claude.EFFORTS:
            payload = ModelAdapter({"alias": "claude-fable-5-2", "base": "https://api.anthropic.com",
                                    "reasoning_effort": effort}).payload([])
            self.assertEqual(payload["output_config"], {"effort": effort})
        for effort in ("none", "minimal"):
            with self.subTest(effort=effort), self.assertRaisesRegex(ValueError, "Claude takes low"):
                ModelAdapter({"alias": "claude-fable-5-2", "base": "https://api.anthropic.com", "reasoning_effort": effort})
        for option in ({"temperature": 0.0}, {"top_p": 0.9}, {"top_k": 5}, {"service_tier": "flex"}):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "Unsupported options"):
                ModelAdapter({"alias": "claude-haiku-5-5", "base": "https://api.anthropic.com", **option})
        with self.assertRaisesRegex(ValueError, "workspace_id"):
            ModelAdapter({"alias": "claude-haiku-5-5", "base": "https://api.anthropic.com", "workspace_id": 7})


class EncodingTests(unittest.TestCase):
    def test_payload_lifts_system_and_sets_thinking_effort_cache_and_one_call_per_turn(self):
        adapter = ModelAdapter({"alias": "claude-opus-5-6", "base": "https://api.anthropic.com",
                                "max_tokens": 32000, "reasoning_effort": "high"})
        history = [adapter.encode_message({"role": "system", "content": "be precise"}),
                   adapter.encode_message({"role": "user", "content": [{"type": "text", "text": "Count."},
                                                                        {"type": "text", "text": ""}]})]
        payload = adapter.payload(history, [Probe().public_schema()], "auto")
        self.assertEqual(payload, {
            "model": "claude-opus-5-6", "max_tokens": 32000, "system": "be precise",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Count."}]}],
            "thinking": {"type": "adaptive", "display": "summarized"}, "cache_control": {"type": "ephemeral"},
            "output_config": {"effort": "high"},
            "tools": [{"name": "Probe_Tool", "description": "Offline perception probe",
                       "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"})
        self.assertEqual(adapter.payload(history, [Probe().public_schema()], "none")["tool_choice"], {"type": "none"})
        self.assertEqual(adapter.payload(history, [Probe().public_schema()], "required")["tool_choice"],
                         {"type": "any", "disable_parallel_tool_use": True})
        self.assertFalse({"tools", "tool_choice", "seed"} & set(adapter.payload(history, None, "none", seed=3)))

    def test_fallbacks_are_on_except_on_haiku_and_can_be_turned_off(self):
        for alias in CLAUDE:
            with self.subTest(alias=alias):
                payload = ModelAdapter({"alias": alias, "base": "https://api.anthropic.com"}).payload([])
                if alias == "claude-haiku-5-5":
                    self.assertFalse({"betas", "fallbacks"} & set(payload))
                else:
                    self.assertEqual((payload["betas"], payload["fallbacks"]), ([claude.FALLBACK_BETA], "default"))
        off = ModelAdapter({"alias": "claude-opus-5-6", "base": "https://api.anthropic.com", "fallbacks": "none"})
        self.assertFalse({"betas", "fallbacks"} & set(off.payload([])))
        for bad in ([{"model": "claude-opus-4-8"}], "on", True):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "fallbacks must be"):
                ModelAdapter({"alias": "claude-opus-5-6", "base": "https://api.anthropic.com", "fallbacks": bad})

    def test_fallback_reply_goes_back_without_the_declined_models_thinking_and_calls(self):
        content = [copy.deepcopy(THINKING), {"type": "text", "text": "Counting the "},
                   {"type": "tool_use", "id": "toolu_0", "name": "Probe_Tool", "input": {"query": "declined"}},
                   {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
                   {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
                   {"type": "server_tool_use", "id": "srvtoolu_2", "name": "web_search", "input": {}},
                   copy.deepcopy(FALLBACK), {"type": "thinking", "thinking": "Continue.", "signature": "b3RoZXI="},
                   {"type": "text", "text": "birds."}]
        self.assertEqual([b.get("id") or b["type"] for b in claude.echo_content(content)],
                         ["text", "srvtoolu_1", "web_search_tool_result", "fallback", "thinking", "text"])
        self.assertEqual(claude.echo_content(reply("x")["content"]), reply("x")["content"])
        self.assertIsNone(claude.fallback_info(reply("x")))

    def test_resize_rule_matches_anthropics_reference_examples(self):
        self.assertEqual(claude.resized_size(1075, 1520, 1568, 1568), (924, 1307))
        self.assertEqual(claude.resized_size(1920, 1080, 1568, 1568), (1456, 819))
        self.assertEqual(claude.resized_size(1920, 1080), (1920, 1080))
        self.assertEqual(claude.resized_size(3840, 2160), (2576, 1449))

    def test_images_go_unchanged_when_read_at_full_size_and_downsized_or_converted_otherwise(self):
        small = data_url(Image.new("RGB", (64, 48), "red"), "PNG")
        block = claude.image_block(small)
        self.assertEqual(block["source"], {"type": "base64", "media_type": "image/png", "data": small.split(",", 1)[1]})
        large = claude.image_block(data_url(Image.new("RGB", (4000, 3000), "blue"), "JPEG"))
        self.assertEqual(large["source"]["media_type"], "image/jpeg")
        self.assertEqual(decoded(large).size, claude.resized_size(4000, 3000))
        self.assertLessEqual(max(decoded(large).size), 2576)
        tall = claude.image_block(data_url(Image.new("RGBA", (300, 9000), (0, 0, 0, 0)), "PNG"))
        self.assertEqual((tall["source"]["media_type"], decoded(tall).size), ("image/png", claude.resized_size(300, 9000)))
        bmp = claude.image_block(data_url(Image.new("RGB", (20, 10), "green"), "BMP"))
        self.assertEqual((bmp["source"]["media_type"], decoded(bmp).size), ("image/png", (20, 10)))
        self.assertEqual(claude.image_block("https://example.com/a.png"),
                         {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}})
        for bad in ("file:///tmp/a.png", "data:image/png;base64,***", ""):
            with self.subTest(url=bad), self.assertRaises(ValueError):
                claude.image_block(bad)


class AgentLoopTests(unittest.TestCase):
    def test_tool_turn_goes_back_verbatim_and_image_evidence_rides_in_the_tool_result(self):
        main, fixed, probe = agent([reply("Let me look.", [("toolu_1", "Probe_Tool", {"query": "count"})]),
                                    reply("<answer>2</answer>")])
        result = main.generate([{"type": "image", "value": IMAGE}, {"type": "text", "value": "How many?"}])
        self.assertEqual(result["prediction"], "2")
        self.assertEqual([call.arguments for call in probe.invocations], [{"query": "count"}])
        first, second = fixed.requests[0]["messages"], fixed.requests[1]["messages"]
        self.assertEqual(fixed.requests[0]["system"], "fixture system")
        self.assertEqual(second[:len(first)], first)  # append-only: earlier turns never change
        self.assertIn("image", [b["type"] for b in first[0]["content"]])
        added = second[len(first):]
        self.assertEqual([m["role"] for m in added], ["assistant", "user", "user"])
        self.assertEqual(added[0]["content"], reply("Let me look.", [("toolu_1", "Probe_Tool", {"query": "count"})])["content"])
        tool_result = added[1]["content"][0]
        self.assertEqual((tool_result["type"], tool_result["tool_use_id"]), ("tool_result", "toolu_1"))
        self.assertEqual([b["type"] for b in tool_result["content"]], ["text", "image"])
        self.assertNotIn("is_error", tool_result)
        self.assertTrue(added[2]["content"][0]["text"].startswith("Environment Update"))
        self.assertEqual(result["extra_records"]["usage"]["total"]["input_tokens"], 20)
        self.assertEqual(result["extra_records"]["trajectory"]["messages"][-1],
                         {"role": "assistant", "content": [{"type": "text", "text": "<answer>2</answer>"}]})
        self.assertFalse(any("fallback" in turn for turn in result["extra_records"]["trajectory"]["chat_history"]))

    def test_fallback_turns_are_recorded_and_only_the_fallback_models_call_runs(self):
        declined = [copy.deepcopy(THINKING), {"type": "text", "text": "Counting the "},
                    {"type": "tool_use", "id": "toolu_0", "name": "Probe_Tool", "input": {"query": "declined"}}]
        served = [copy.deepcopy(FALLBACK), {"type": "thinking", "thinking": "Continue.", "signature": "b3RoZXI="},
                  {"type": "text", "text": "birds."},
                  {"type": "tool_use", "id": "toolu_1", "name": "Probe_Tool", "input": {"query": "count"}}]
        first = dict(reply(), content=declined + served, model="claude-opus-5", stop_reason="tool_use",
                     usage={"input_tokens": 10, "output_tokens": 6, "iterations": [
                         iteration("message", "claude-opus-5-6", 4), iteration("fallback_message", "claude-opus-5", 6)]})
        # Later turns go straight to the fallback model, with no fallback block.
        sticky = dict(reply("<answer>2</answer>"), model="claude-opus-5",
                      usage={"input_tokens": 30, "output_tokens": 3, "iterations": [
                          iteration("fallback_message", "claude-opus-5", 3)]})
        main, fixed, probe = agent([first, sticky])
        result = main.generate("How many birds?")
        self.assertEqual(result["prediction"], "2")
        self.assertEqual([call.arguments for call in probe.invocations], [{"query": "count"}])
        echoed = next(m for m in fixed.requests[1]["messages"] if m["role"] == "assistant")
        self.assertEqual([b["type"] for b in echoed["content"]], ["text", "fallback", "thinking", "text", "tool_use"])
        self.assertEqual(fixed.requests[1]["messages"][-2]["content"][0]["tool_use_id"], "toolu_1")
        turns = result["extra_records"]["trajectory"]["chat_history"]
        self.assertEqual(turns[0]["assistant"]["content"], "Counting the birds.")
        self.assertEqual({k: turns[0]["fallback"][k] for k in ("served_by", "stop_reason", "switches")},
                         {"served_by": "claude-opus-5", "stop_reason": "tool_use",
                          "switches": [{"from": "claude-opus-5-6", "to": "claude-opus-5", "category": "cyber"}]})
        self.assertEqual([i["model"] for i in turns[0]["fallback"]["iterations"]], ["claude-opus-5-6", "claude-opus-5"])
        self.assertEqual((turns[1]["fallback"]["served_by"], turns[1]["fallback"]["switches"]), ("claude-opus-5", []))
        self.assertEqual(result["extra_records"]["usage"]["total"]["output_tokens"], 9)

    def test_failed_tool_and_multiple_calls_return_errors_without_running(self):
        def fail(call, memory):
            return CapabilityResult(ok=False, error={"code": "backend_failed", "message": "down"},
                                    payload={"ok": False, "error": {"code": "backend_failed", "message": "down"}})
        main, fixed, probe = agent([reply(calls=[("toolu_1", "Probe_Tool", {"query": "a"})]), reply("<answer>x</answer>")],
                                   Probe(fail))
        main.generate("Question")
        result = fixed.requests[1]["messages"][-1]["content"][0]
        self.assertEqual(result, {"type": "tool_result", "tool_use_id": "toolu_1", "content": "backend_failed: down",
                                  "is_error": True})
        main, fixed, probe = agent([reply(calls=[("a", "Probe_Tool", {"query": "a"}), ("b", "Probe_Tool", {"query": "b"})]),
                                    reply("<answer>recovered</answer>")])
        self.assertEqual(main.generate("Question")["prediction"], "recovered")
        self.assertEqual(probe.invocations, [])
        results = [m["content"][0] for m in fixed.requests[1]["messages"] if m["role"] == "user"
                   and m["content"][0]["type"] == "tool_result"]
        self.assertEqual([r["tool_use_id"] for r in results], ["a", "b"])
        self.assertTrue(all(r["is_error"] and r["content"].startswith("multiple_tool_calls_not_allowed") for r in results))

    def test_cut_off_call_is_not_run_refusal_fails_and_plain_text_is_an_answer(self):
        main, fixed, probe = agent([reply(calls=[("toolu_1", "Probe_Tool", {"query": "a"})], stop="max_tokens"),
                                    reply("<answer>done</answer>")])
        self.assertEqual(main.generate("Question")["prediction"], "done")
        self.assertEqual(probe.invocations, [])
        self.assertTrue(fixed.requests[1]["messages"][-1]["content"][0]["content"].startswith("incomplete_tool_call"))
        main, fixed, probe = agent([dict(reply("I can't help with that."), stop_reason="refusal",
                                         stop_details={"type": "refusal", "category": None})])
        self.assertEqual(main.generate("Question")["prediction"], MainAgent.fail_msg)
        self.assertEqual(len(fixed.requests), 1)
        main, fixed, _ = agent([reply("plain answer")])
        self.assertEqual(main.generate("Question")["prediction"], "plain answer")
        with self.assertRaisesRegex(RuntimeError, "content must be a list"):
            ModelAdapter({"alias": "claude-opus-5-6", "base": "https://api.anthropic.com"}).parse({"content": None}, 0)

    def test_last_turn_nudge_without_extra_request(self):
        main, fixed, probe = agent([reply(calls=[("toolu_1", "Probe_Tool", {"query": "a"})])], max_iterations=1)
        result = main.generate("Question")
        self.assertEqual(result["prediction"], MainAgent.limit_msg)
        self.assertEqual(fixed.requests[0]["messages"][-1]["content"][0]["text"],
                         "Please provide your best final answer now if enough information is available.")
        self.assertEqual(len(fixed.requests), 1)

    def test_text_generation_and_auxiliary_model_use_medium_effort_and_flag_cut_off_replies(self):
        fixed = FixedModel([reply("code")])
        adapter = ModelAdapter({"alias": "claude-sonnet-5-6", "base": "https://api.anthropic.com"}, requester=fixed)
        self.assertEqual(adapter.generate_text([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                                               max_tokens=4096), "code")
        self.assertEqual({k: fixed.requests[0][k] for k in ("system", "max_tokens", "output_config", "fallbacks")},
                         {"system": "s", "max_tokens": 4096, "output_config": {"effort": "medium"}, "fallbacks": "default"})
        aux = AuxiliaryModel({"alias": "claude-haiku-5-5", "base": "https://api.anthropic.com", "key": "k"})
        self.assertIsNone(aux.client)
        with patch.object(claude, "client", return_value="sdk"), \
                patch.object(claude, "send", side_effect=[reply("summary"), reply("partial", stop="max_tokens")]) as send:
            self.assertEqual(aux.generate("Summarize", temperature=0.0, max_tokens=512), "summary")
            with self.assertRaisesRegex(IncompleteReply, "token limit"):
                aux.generate("Summarize", require_complete=True)
        body = send.call_args_list[0].args[1]
        self.assertEqual((body["max_tokens"], body["output_config"]), (512, {"effort": "medium"}))
        self.assertFalse({"temperature", "fallbacks"} & set(body))  # Haiku 5.5 has no fallback


@unittest.skipUnless(importlib.util.find_spec("anthropic") and claude.MIN_SDK <= tuple(
    int(p) for p in __import__("anthropic").__version__.split(".")[:2]), "needs anthropic>=2.15")
class SdkTransportTests(unittest.TestCase):
    def events(self, message):
        """Server-sent events for a streamed reply with one text block and one tool call."""
        start = dict(message, content=[], stop_reason=None)
        events = [("message_start", {"type": "message_start", "message": start})]
        for index, block in enumerate(message["content"]):
            if block["type"] == "text":
                events += [("content_block_start", {"type": "content_block_start", "index": index,
                                                    "content_block": {"type": "text", "text": ""}}),
                           ("content_block_delta", {"type": "content_block_delta", "index": index,
                                                    "delta": {"type": "text_delta", "text": block["text"]}})]
            elif block["type"] == "thinking":
                events += [("content_block_start", {"type": "content_block_start", "index": index,
                                                    "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                           ("content_block_delta", {"type": "content_block_delta", "index": index,
                                                    "delta": {"type": "thinking_delta", "thinking": block["thinking"]}}),
                           ("content_block_delta", {"type": "content_block_delta", "index": index,
                                                    "delta": {"type": "signature_delta", "signature": block["signature"]}})]
            elif block["type"] == "fallback":
                events.append(("content_block_start", {"type": "content_block_start", "index": index,
                                                       "content_block": block}))
            else:
                events += [("content_block_start", {"type": "content_block_start", "index": index,
                                                    "content_block": dict(block, input={})}),
                           ("content_block_delta", {"type": "content_block_delta", "index": index,
                                                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}})]
            events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
        events += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": message["stop_reason"],
                                                                         "stop_sequence": None},
                                      "usage": {k: message["usage"][k] for k in ("output_tokens", "iterations")
                                                if k in message["usage"]}}),
                   ("message_stop", {"type": "message_stop"})]
        return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)

    def test_streamed_reply_parses_and_api_errors_become_runtime_errors(self):
        import anthropic
        import httpx2
        seen = []
        expected = reply("Let me look.", [("toolu_1", "Probe_Tool", {"query": "count"})])

        def handler(request):
            seen.append((request.url.path, dict(request.headers), json.loads(request.content)))
            if len(seen) == 1:
                return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=self.events(expected))
            return httpx2.Response(400, json={"type": "error", "error": {"type": "invalid_request_error",
                                                                         "message": "fixture rejection"}})
        sdk = anthropic.Anthropic(api_key="fixture", base_url="https://api.anthropic.com", max_retries=0,
                                  default_headers={"anthropic-workspace-id": "wrkspc_fixture"},
                                  http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
        adapter = ModelAdapter({"alias": "claude-opus-5-6", "base": "https://api.anthropic.com", "key": "fixture",
                                "workspace_id": "wrkspc_fixture"})
        with patch.object(claude, "client", return_value=sdk) as made:
            body = adapter.payload([adapter.encode_message({"role": "user", "content": "How many?"})],
                                   [Probe().public_schema()])
            response = adapter.request(body["messages"], [Probe().public_schema()])
            made.assert_called_once_with("https://api.anthropic.com", "fixture", 600, 8, "wrkspc_fixture")
            text, calls, content = adapter.parse(response, 0)
            self.assertEqual((text, [c["args"] for c in calls]), ("Let me look.", [{"query": "count"}]))
            self.assertEqual([b["type"] for b in content], ["thinking", "text", "tool_use"])
            self.assertEqual(content[0]["signature"], THINKING["signature"])
            json.dumps(response)  # plain JSON, safe for trajectories
            path, headers, sent = seen[0]
            self.assertEqual((path, headers["anthropic-workspace-id"]), ("/v1/messages", "wrkspc_fixture"))
            self.assertIn(claude.FALLBACK_BETA, headers["anthropic-beta"])
            self.assertNotIn("betas", sent)
            self.assertEqual({k: sent[k] for k in ("model", "thinking", "cache_control", "stream", "fallbacks")},
                             {"model": "claude-opus-5-6", "thinking": {"type": "adaptive", "display": "summarized"},
                              "cache_control": {"type": "ephemeral"}, "stream": True, "fallbacks": "default"})
            with self.assertRaisesRegex(RuntimeError, "HTTP 400: .*fixture rejection"):
                adapter.request(body["messages"])

    def test_streamed_fallback_reply_keeps_the_switch_and_served_by_model(self):
        import anthropic
        import httpx2
        streamed = dict(reply("<answer>2</answer>"), model="claude-opus-5",
                        content=[copy.deepcopy(FALLBACK), {"type": "text", "text": "<answer>2</answer>"}],
                        usage={"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0,
                               "cache_creation_input_tokens": 0, "iterations": [
                                   iteration("message", "claude-opus-5-6", 0),
                                   iteration("fallback_message", "claude-opus-5", 5)]})
        sent, replies = [], [streamed, reply("<answer>2</answer>")]
        handler = lambda request: (sent.append(dict(request.headers)), httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, text=self.events(replies.pop(0))))[1]
        sdk = anthropic.Anthropic(api_key="fixture", base_url="https://api.anthropic.com", max_retries=0,
                                  http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
        adapter = ModelAdapter({"alias": "claude-opus-5-6", "base": "https://api.anthropic.com", "key": "fixture"})
        with patch.object(claude, "client", return_value=sdk):
            response = adapter.request([adapter.encode_message({"role": "user", "content": "How many?"})])
        self.assertEqual(adapter.parse(response, 0)[0], "<answer>2</answer>")
        self.assertEqual(response["content"][0], FALLBACK)
        info = adapter.fallback_info(response)
        self.assertEqual((info["served_by"], [i["type"] for i in info["iterations"]]),
                         ("claude-opus-5", ["message", "fallback_message"]))
        json.dumps(response)
        off = ModelAdapter({"alias": "claude-opus-5-6", "base": "https://api.anthropic.com", "key": "fixture",
                            "fallbacks": "none"})
        with patch.object(claude, "client", return_value=sdk):
            off.request([off.encode_message({"role": "user", "content": "How many?"})])
        self.assertNotIn("server-side-fallback", sent[-1].get("anthropic-beta", ""))

    def test_client_settings(self):
        sdk = claude.client("https://api.anthropic.com", "fixture", 30, 2, "wrkspc_fixture")
        self.assertEqual((sdk.api_key, sdk.max_retries, sdk.timeout), ("fixture", 2, 30))
        self.assertEqual(sdk.default_headers["anthropic-workspace-id"], "wrkspc_fixture")


if __name__ == "__main__":
    unittest.main()
