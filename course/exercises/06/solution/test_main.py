"""Tests for lesson 6. They use a scripted fake model, so they need no Ollama and no API key."""

import pytest
from course_support.fakes import scripted, tool_call_message
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
)
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt

from main import (
    MAX_ORDER_QUANTITY,
    MODEL_NAME,
    SYSTEM_PROMPT,
    AuditLog,
    Reply,
    ask_agent,
    cap_order_size,
    check_stock,
    clean_question,
    decide,
    describe_requests,
    make_approval,
    make_limits,
    make_model,
    make_privacy_middleware,
    make_summariser,
    make_support_agent,
    make_tools,
    pending_approvals,
    price_for,
    reply_from,
)

ORDER_LINE = "place_order({'sku': 'MUG-01', 'quantity': 3})"
TOO_BIG = "Orders over 10 units need a person. Ask the customer to contact the shop."


def order_call(quantity, call_id="o1", sku="MUG-01"):
    """A model reply that asks to place an order."""
    return tool_call_message("place_order", {"sku": sku, "quantity": quantity}, call_id=call_id)


def stock_call(call_id="s1"):
    return tool_call_message("check_stock", {"sku": "MUG-01"}, call_id=call_id)


def tool_call(name, args, call_id="call_1"):
    """A tool call as it appears in `AIMessage.tool_calls`."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def config(thread_id="t1"):
    return {"configurable": {"thread_id": thread_id}}


def agent_for(*replies, **options):
    """A model that plays `replies`, the list that collects the orders, and the support agent built on them."""
    model = scripted(*replies)
    orders = []
    return model, orders, make_support_agent(model, orders, **options)


def run(agent, text, thread_id="t1"):
    """Call the agent straight away, without `ask_agent`, and return the result dictionary."""
    return agent.invoke({"messages": [{"role": "user", "content": text}]}, config(thread_id))


def resume(agent, decisions, thread_id="t1"):
    """Answer a paused run straight away, without `decide`."""
    return agent.invoke(Command(resume={"decisions": decisions}), config(thread_id))


# --- the shop, the model, Reply and describe_requests (written for you) ---


def test_make_model_returns_an_ollama_chat_model():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert (model.model, model.temperature) == (MODEL_NAME, 0)


def test_the_read_only_shop_functions_work_without_a_model():
    assert check_stock("MUG-01") == 12
    assert price_for("MUG-01", 3) == "£25.50"


def test_place_order_adds_the_order_to_the_list_it_is_given():
    orders = []
    place_order = make_tools(orders)[2]
    assert place_order.name == "place_order"
    assert place_order.invoke({"sku": "MUG-01", "quantity": 3}) == "Order placed: 3 x MUG-01 for £25.50."
    assert orders == [{"sku": "MUG-01", "quantity": 3}]


@pytest.mark.parametrize("sku, quantity, text", [("NOPE", 1, "Unknown SKU 'NOPE'"), ("MUG-01", 13, "Only 12 of MUG-01")])
def test_place_order_answers_a_problem_with_an_error_message_and_places_nothing(sku, quantity, text):
    orders = []
    message = make_tools(orders)[2].invoke(tool_call("place_order", {"sku": sku, "quantity": quantity}))
    assert (message.status, text in message.content, orders) == ("error", True, [])


def test_clean_question_strips_the_spaces_and_rejects_a_blank_question():
    assert clean_question("  Hello \n") == "Hello"
    with pytest.raises(ValueError, match="The question must not be empty."):
        clean_question("  ")


def test_describe_requests_gives_one_line_for_each_waiting_action():
    first = Interrupt(value={"action_requests": [{"name": "place_order", "args": {"sku": "A"}}], "review_configs": []})
    second = Interrupt(value={"action_requests": [{"name": "b", "args": {}}, {"name": "c", "args": {"n": 1}}]})
    assert describe_requests([first, second]) == ["place_order({'sku': 'A'})", "b({})", "c({'n': 1})"]
    assert describe_requests([]) == []


# --- make_privacy_middleware ---


def test_the_privacy_middleware_is_an_email_middleware_and_a_phone_middleware():
    email, phone = make_privacy_middleware()
    assert isinstance(email, PIIMiddleware) and isinstance(phone, PIIMiddleware)
    assert (email.pii_type, email.strategy) == ("email", "redact")
    assert (phone.pii_type, phone.strategy) == ("phone", "redact")


def test_the_model_sees_placeholders_instead_of_an_email_address_and_a_phone_number():
    model = scripted("Thanks.")
    agent = create_agent(model, make_tools([]), middleware=make_privacy_middleware())
    result = agent.invoke({"messages": "I am jo.smith@example.com, phone 07700 900123 or +44 7700 900124."})
    expected = "I am [REDACTED_EMAIL], phone [REDACTED_PHONE] or [REDACTED_PHONE]."
    assert model.calls[0][-1].content == expected
    assert result["messages"][0].content == expected


def test_text_that_holds_no_email_or_phone_number_is_left_alone():
    model = scripted("Thanks.")
    agent = create_agent(model, make_tools([]), middleware=make_privacy_middleware())
    text = "Order 12345 of MUG-01 costs £8.50 and my number is 0770."
    agent.invoke({"messages": text})
    assert model.calls[0][-1].content == text


# --- make_limits ---


def test_make_limits_returns_a_model_limit_and_then_a_tool_limit():
    model_limit, tool_limit = make_limits(3, 2)
    assert isinstance(model_limit, ModelCallLimitMiddleware) and isinstance(tool_limit, ToolCallLimitMiddleware)
    assert (model_limit.run_limit, model_limit.exit_behavior) == (3, "end")
    assert tool_limit.run_limit == 2


def test_the_model_limit_ends_a_run_that_never_stops_with_a_message_and_no_error():
    model = scripted(*[stock_call(f"s{i}") for i in range(10)])
    agent = create_agent(model, make_tools([]), middleware=make_limits(max_model_calls=3))
    messages = agent.invoke({"messages": "Keep checking."})["messages"]
    assert len(model.calls) == 3
    assert messages[-1].text == "Model call limits exceeded: run limit (3/3)"
    assert isinstance(messages[-1], AIMessage)


def test_the_tool_limit_blocks_the_later_tool_calls_and_the_run_goes_on():
    model = scripted(*[order_call(1, f"o{i}") for i in range(4)], "Only two went through.")
    orders = []
    agent = create_agent(model, make_tools(orders), middleware=make_limits(max_model_calls=10, max_tool_calls=2))
    messages = agent.invoke({"messages": "Order four."})["messages"]
    results = [m for m in messages if isinstance(m, ToolMessage)]
    assert [m.status for m in results] == ["success", "success", "error", "error"]
    assert results[2].content == "Tool call limit exceeded. Do not make additional tool calls."
    assert len(orders) == 2
    assert messages[-1].text == "Only two went through."


def test_the_default_limits_are_six_model_calls_and_four_tool_calls():
    model = scripted(*[order_call(1, f"o{i}") for i in range(20)])
    orders = []
    agent = create_agent(model, make_tools(orders), middleware=make_limits())
    messages = agent.invoke({"messages": "Keep ordering."})["messages"]
    assert len(model.calls) == 6
    assert len(orders) == 4
    assert [m.status for m in messages if isinstance(m, ToolMessage)].count("error") == 2


# --- make_summariser ---


def test_the_summariser_replaces_the_old_messages_with_a_summary_from_its_own_model():
    summary_model = scripted("The customer wants mugs.")
    model = scripted(stock_call("s1"), stock_call("s2"), "Done.")
    middleware = make_summariser(summary_model, trigger_messages=4, keep_messages=2)
    assert isinstance(middleware, SummarizationMiddleware)
    agent = create_agent(model, make_tools([]), middleware=[middleware])
    result = agent.invoke({"messages": "How many mugs?"})
    assert len(summary_model.calls) == 1
    third_call = model.calls[2]
    assert "The customer wants mugs." in third_call[0].content
    assert [m.type for m in third_call] == ["human", "ai", "tool"]
    assert result["messages"][-1].text == "Done."


def test_the_summariser_leaves_a_short_conversation_alone():
    summary_model = scripted("never used")
    model = scripted(stock_call(), "12 mugs.")
    agent = create_agent(model, make_tools([]), middleware=[make_summariser(summary_model)])
    agent.invoke({"messages": "How many mugs?"})
    assert summary_model.calls == []
    assert [m.type for m in model.calls[1]] == ["human", "ai", "tool"]


# --- AuditLog ---


def test_a_new_audit_log_is_a_middleware_with_no_lines():
    log = AuditLog()
    assert isinstance(log, AgentMiddleware)
    assert log.lines == []


def test_before_model_notes_the_number_of_messages_and_changes_nothing():
    log = AuditLog()
    assert log.before_model({"messages": ["a", "b", "c"]}, None) is None
    assert log.lines == ["model call, messages so far: 3"]


def test_wrap_tool_call_notes_the_call_and_the_result_and_returns_the_result():
    log = AuditLog()
    request = ToolCallRequest(
        tool_call=tool_call("check_stock", {"sku": "MUG-01"}, "c1"), tool=None, state={}, runtime=None
    )
    seen = []
    answer = ToolMessage("12", tool_call_id="c1")

    def handler(received):
        seen.append(received)
        return answer

    assert log.wrap_tool_call(request, handler) is answer
    assert seen == [request]
    assert log.lines == ["tool check_stock({'sku': 'MUG-01'})", "tool result: 12"]


def test_after_agent_notes_the_number_of_messages_and_changes_nothing():
    log = AuditLog()
    assert log.after_agent({"messages": ["a", "b"]}, None) is None
    assert log.lines == ["done, messages in all: 2"]


def test_the_audit_log_follows_a_whole_run_in_order():
    log = AuditLog()
    _, _, agent = agent_for(stock_call(), "12 mugs.", audit=log)
    run(agent, "How many mugs?")
    assert log.lines == [
        "model call, messages so far: 1",
        "tool check_stock({'sku': 'MUG-01'})",
        "tool result: 12",
        "model call, messages so far: 3",
        "done, messages in all: 4",
    ]


def test_the_audit_log_does_not_change_the_conversation():
    _, _, plain = agent_for(stock_call(), "12 mugs.")
    _, _, audited = agent_for(stock_call(), "12 mugs.", audit=AuditLog())
    kinds = lambda result: [(m.type, m.content) for m in result["messages"]]  # noqa: E731
    assert kinds(run(audited, "How many mugs?")) == kinds(run(plain, "How many mugs?"))


def test_the_audit_log_is_outside_the_order_cap_so_it_sees_the_blocked_call():
    log = AuditLog()
    _, orders, agent = agent_for(order_call(50), "Sorry.", audit=log)
    run(agent, "Order 50 mugs.")
    resume(agent, [{"type": "approve"}])
    assert orders == []
    assert "tool place_order({'sku': 'MUG-01', 'quantity': 50})" in log.lines
    assert f"tool result: {TOO_BIG}" in log.lines


# --- cap_order_size ---


def make_request(name, args, call_id="c1"):
    return ToolCallRequest(tool_call=tool_call(name, args, call_id), tool=None, state={}, runtime=None)


def test_cap_order_size_is_a_middleware():
    assert isinstance(cap_order_size, AgentMiddleware)


def test_a_small_order_goes_through_to_the_tool():
    request = make_request("place_order", {"sku": "MUG-01", "quantity": 3})
    answer = ToolMessage("Order placed.", tool_call_id="c1")
    seen = []

    def handler(received):
        seen.append(received)
        return answer

    assert cap_order_size.wrap_tool_call(request, handler) is answer
    assert seen == [request]


def test_a_large_order_is_answered_with_an_error_and_the_tool_does_not_run():
    request = make_request("place_order", {"sku": "MUG-01", "quantity": 50}, call_id="big")
    message = cap_order_size.wrap_tool_call(request, lambda _: pytest.fail("The tool must not run."))
    assert isinstance(message, ToolMessage)
    assert (message.status, message.tool_call_id, message.name) == ("error", "big", "place_order")
    assert message.content == TOO_BIG


@pytest.mark.parametrize("quantity, blocked", [(MAX_ORDER_QUANTITY, False), (MAX_ORDER_QUANTITY + 1, True)])
def test_the_cap_is_exactly_the_largest_allowed_order(quantity, blocked):
    ran = []
    request = make_request("place_order", {"sku": "MUG-01", "quantity": quantity})
    cap_order_size.wrap_tool_call(request, lambda r: ran.append(r) or ToolMessage("ok", tool_call_id="c1"))
    assert bool(ran) is not blocked


def test_the_cap_only_looks_at_orders():
    ran = []
    request = make_request("price_for", {"sku": "MUG-01", "quantity": 50})
    cap_order_size.wrap_tool_call(request, lambda r: ran.append(r) or ToolMessage("£425.00", tool_call_id="c1"))
    assert ran == [request]


# --- make_approval ---


def test_make_approval_is_a_human_in_the_loop_middleware_for_place_order_only():
    approval = make_approval()
    assert isinstance(approval, HumanInTheLoopMiddleware)
    assert list(approval.interrupt_on) == ["place_order"]
    assert approval.interrupt_on["place_order"]["allowed_decisions"] == ["approve", "reject"]


def test_the_approval_pauses_the_run_before_an_order_is_placed():
    model, orders, agent = agent_for(order_call(3), "Done.")
    result = run(agent, "Order 3 mugs.")
    (interrupt,) = result["__interrupt__"]
    assert interrupt.value["action_requests"][0]["args"] == {"sku": "MUG-01", "quantity": 3}
    assert interrupt.value["review_configs"][0]["allowed_decisions"] == ["approve", "reject"]
    assert orders == []
    assert len(model.calls) == 1
    assert agent.get_state(config()).next


def test_tools_that_only_read_need_no_approval():
    _, _, agent = agent_for(stock_call(), tool_call_message("price_for", {"sku": "MUG-01", "quantity": 2}), "Done.")
    result = run(agent, "Stock and price?")
    assert "__interrupt__" not in result
    assert result["messages"][-1].text == "Done."


def test_a_person_cannot_edit_an_order_because_only_approve_and_reject_are_allowed():
    _, orders, agent = agent_for(order_call(3), "Done.")
    run(agent, "Order 3 mugs.")
    edit = {"type": "edit", "edited_action": {"name": "place_order", "args": {"sku": "MUG-01", "quantity": 9}}}
    with pytest.raises(ValueError, match="not allowed"):
        resume(agent, [edit])
    assert orders == []


# --- make_support_agent ---


def test_the_support_agent_is_a_graph_that_offers_the_three_shop_tools():
    model, _, agent = agent_for("Hello!")
    assert isinstance(agent, CompiledStateGraph)
    run(agent, "Hello")
    assert model.bindings == [{"tool_names": ["check_stock", "price_for", "place_order"], "tool_choice": None}]


def test_the_support_agent_keeps_the_system_prompt():
    model, _, agent = agent_for("Hello!")
    run(agent, "Hello")
    assert isinstance(model.calls[0][0], SystemMessage)
    assert model.calls[0][0].content == SYSTEM_PROMPT


def test_the_support_agent_masks_personal_data_before_the_model_sees_it():
    model, _, agent = agent_for("Thanks.")
    run(agent, "Write to me at jo.smith@example.com")
    assert model.calls[0][-1].content == "Write to me at [REDACTED_EMAIL]"


def test_an_approved_order_is_placed_and_the_agent_carries_on():
    model, orders, agent = agent_for(order_call(3), "Your 3 mugs are ordered.")
    run(agent, "Order 3 mugs.")
    result = resume(agent, [{"type": "approve"}])
    assert orders == [{"sku": "MUG-01", "quantity": 3}]
    assert result["messages"][-2].content == "Order placed: 3 x MUG-01 for £25.50."
    assert result["messages"][-1].text == "Your 3 mugs are ordered."
    assert len(model.calls) == 2


def test_a_rejected_order_is_not_placed_and_the_model_is_told():
    model, orders, agent = agent_for(order_call(3), "Understood, no order.")
    run(agent, "Order 3 mugs.")
    resume(agent, [{"type": "reject", "message": "Not today."}])
    assert orders == []
    told = model.calls[1][-1]
    assert (told.type, told.status) == ("tool", "error")
    assert "Not today." in told.content


def test_a_large_order_is_still_blocked_after_a_person_approves_it():
    model, orders, agent = agent_for(order_call(50), "I cannot place that order.")
    run(agent, "Order 50 mugs.")
    resume(agent, [{"type": "approve"}])
    assert orders == []
    assert model.calls[1][-1].content == TOO_BIG


def test_make_support_agent_passes_the_limits_on():
    model, _, agent = agent_for(*[stock_call(f"s{i}") for i in range(10)], max_model_calls=2)
    run(agent, "Keep checking.")
    assert len(model.calls) == 2


def test_make_support_agent_uses_the_extra_middleware():
    seen = []

    class Spy(AgentMiddleware):
        def before_model(self, state, runtime):
            seen.append(len(state["messages"]))

    _, _, agent = agent_for("Hello!", extra_middleware=[Spy()])
    run(agent, "Hello")
    assert seen == [1]


def test_the_extra_middleware_comes_before_the_audit_log():
    events = []

    class Spy(AgentMiddleware):
        def before_model(self, state, runtime):
            events.append("spy")

    class NotingAuditLog(AuditLog):
        def before_model(self, state, runtime):
            events.append("audit log")
            return super().before_model(state, runtime)

    _, _, agent = agent_for("Hello!", audit=NotingAuditLog(), extra_middleware=[Spy()])
    run(agent, "Hello")
    assert events == ["spy", "audit log"]


def test_the_limits_come_before_the_audit_log_so_a_stopped_run_is_not_logged_as_a_model_call():
    log = AuditLog()
    model, _, agent = agent_for(stock_call(), "Never reached.", audit=log, max_model_calls=1)
    run(agent, "How many mugs?")
    assert len(model.calls) == 1
    assert [line for line in log.lines if line.startswith("model call")] == ["model call, messages so far: 1"]


def test_the_privacy_middleware_is_first_so_that_later_middleware_see_masked_text():
    seen = []

    class Spy(AgentMiddleware):
        def before_model(self, state, runtime):
            seen.append(state["messages"][-1].content)

    _, _, agent = agent_for("Hello!", extra_middleware=[Spy()])
    run(agent, "Mail jo.smith@example.com")
    assert seen == ["Mail [REDACTED_EMAIL]"]


# --- reply_from and ask_agent ---


def test_reply_from_gives_the_text_of_the_last_message_when_the_run_is_over():
    assert reply_from({"messages": [AIMessage("12 mugs.")]}) == Reply(answer="12 mugs.", pending=[])
    assert not reply_from({"messages": [AIMessage("12 mugs.")]}).needs_approval


def test_reply_from_lists_the_actions_that_wait_for_a_decision():
    _, _, agent = agent_for(order_call(3), "Done.")
    reply = reply_from(run(agent, "Order 3 mugs."))
    assert reply == Reply(answer=None, pending=[ORDER_LINE])
    assert reply.needs_approval


def test_ask_agent_answers_a_question_that_needs_no_approval():
    model, _, agent = agent_for(stock_call(), "12 mugs.")
    assert ask_agent(agent, "  How many mugs?  ", "t1") == Reply(answer="12 mugs.")
    assert model.calls[0][-1].content == "How many mugs?"


def test_ask_agent_gives_back_the_waiting_order_instead_of_an_answer():
    _, orders, agent = agent_for(order_call(3), "Done.")
    reply = ask_agent(agent, "Order 3 mugs.", "t1")
    assert (reply.answer, reply.pending, reply.needs_approval, orders) == (None, [ORDER_LINE], True, [])


def test_ask_agent_rejects_a_blank_question_without_calling_the_model():
    model, _, agent = agent_for("never used")
    with pytest.raises(ValueError, match="The question must not be empty."):
        ask_agent(agent, "  ", "t1")
    assert model.calls == []


def test_each_thread_has_its_own_conversation():
    model, _, agent = agent_for("One.", "Two.")
    ask_agent(agent, "First thread.", "a")
    ask_agent(agent, "Second thread.", "b")
    assert [m.content for m in model.calls[1] if m.type == "human"] == ["Second thread."]


# --- pending_approvals and decide ---


def test_pending_approvals_lists_what_waits_in_one_thread():
    _, _, agent = agent_for(order_call(3), "Done.")
    assert pending_approvals(agent, "t1") == []
    ask_agent(agent, "Order 3 mugs.", "t1")
    assert pending_approvals(agent, "t1") == [ORDER_LINE]
    assert pending_approvals(agent, "other") == []


def test_approving_places_the_order_and_gives_the_answer():
    _, orders, agent = agent_for(order_call(3), "Ordered.")
    ask_agent(agent, "Order 3 mugs.", "t1")
    assert decide(agent, "t1", approve=True) == Reply(answer="Ordered.")
    assert orders == [{"sku": "MUG-01", "quantity": 3}]
    assert pending_approvals(agent, "t1") == []


def test_rejecting_with_a_reason_gives_the_model_that_reason():
    model, orders, agent = agent_for(order_call(3), "No order, then.")
    ask_agent(agent, "Order 3 mugs.", "t1")
    reply = decide(agent, "t1", approve=False, reason="The customer changed their mind.")
    assert reply == Reply(answer="No order, then.")
    assert orders == []
    assert "The customer changed their mind." in model.calls[1][-1].content


def test_rejecting_without_a_reason_still_tells_the_model_that_nothing_ran():
    model, orders, agent = agent_for(order_call(3), "No order, then.")
    ask_agent(agent, "Order 3 mugs.", "t1")
    decide(agent, "t1", approve=False)
    assert orders == []
    assert "The tool was not executed." in model.calls[1][-1].content


def test_decide_raises_when_nothing_waits_and_does_not_call_the_model():
    model, _, agent = agent_for("never used")
    with pytest.raises(ValueError, match="Nothing is waiting for approval in thread 'nobody'."):
        decide(agent, "nobody", approve=True)
    assert model.calls == []


def test_decide_answers_every_action_of_one_reply():
    two = AIMessage(content="", tool_calls=[tool_call("place_order", {"sku": "MUG-01", "quantity": 1}, "x"),
                                            tool_call("place_order", {"sku": "PEN-03", "quantity": 2}, "y")])
    _, orders, agent = agent_for(two, "Both ordered.")
    reply = ask_agent(agent, "A mug and two pens.", "t1")
    assert reply.pending == ["place_order({'sku': 'MUG-01', 'quantity': 1})", "place_order({'sku': 'PEN-03', 'quantity': 2})"]
    assert decide(agent, "t1", approve=True) == Reply(answer="Both ordered.")
    # The two tools run at the same time, so the orders can arrive in either order.
    assert sorted(orders, key=lambda order: order["sku"]) == [
        {"sku": "MUG-01", "quantity": 1},
        {"sku": "PEN-03", "quantity": 2},
    ]


def test_decide_can_meet_a_second_pause():
    _, orders, agent = agent_for(order_call(1, "o1"), order_call(2, "o2", "PEN-03"), "All done.")
    ask_agent(agent, "A mug, then two pens.", "t1")
    second = decide(agent, "t1", approve=True)
    assert second == Reply(answer=None, pending=["place_order({'sku': 'PEN-03', 'quantity': 2})"])
    assert orders == [{"sku": "MUG-01", "quantity": 1}]
    assert decide(agent, "t1", approve=False) == Reply(answer="All done.")
    assert orders == [{"sku": "MUG-01", "quantity": 1}]


def test_deciding_in_one_thread_leaves_the_other_thread_waiting():
    _, orders, agent = agent_for(order_call(1, "a"), order_call(2, "b"), "Done.")
    ask_agent(agent, "One mug.", "first")
    ask_agent(agent, "Two mugs.", "second")
    decide(agent, "first", approve=True)
    assert orders == [{"sku": "MUG-01", "quantity": 1}]
    assert pending_approvals(agent, "second") == ["place_order({'sku': 'MUG-01', 'quantity': 2})"]
