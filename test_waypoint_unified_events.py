import numpy as np

import test_waypoint_task_scenarios_common as scenario_common
from test_waypoint_task_scenarios_common import (
    apply_active_agent_queue_mask,
    attach_collaborative_slot_targets,
    build_base_parser,
    build_obstacles_from_xy,
    build_tasks_from_specs,
    call_assignment_provider,
    filter_agent_queues,
    finalize_args,
    format_sim_time,
    merge_agent_queues,
    normalize_agent_queues,
    print_agent_task_sequences,
    refresh_agent_targets,
    remove_task_ids_from_queues,
    resolve_agent_queues_from_provider_payload,
    resolve_assignment_plan,
    resolve_task_points,
    run_task_scenario,
    scenario_is_complete,
    _scenario_obstacle_payloads,
    sync_task_assignments_from_queues,
)


def _default_task_specs(agent_names, task_count):
    raise ValueError("unified_events 需要 assignment_provider 返回 task_specs，已禁用默认固定分配策略。")


def _provider_only_assignment_override(assignment_override):
    sanitized = dict(assignment_override or {})
    for key in (
        "task_specs",
        "agent_queues",
        "initial_agent_queues",
        "injected_agent_queues",
        "reassignment",
    ):
        sanitized.pop(key, None)
    return sanitized


def _dedupe_task_ids(task_ids):
    deduped = []
    seen = set()
    for task_id in task_ids:
        task_id = str(task_id)
        if task_id in seen:
            continue
        deduped.append(task_id)
        seen.add(task_id)
    return deduped


def _normalize_event_type(event_type):
    event_type = str(event_type).strip().lower()
    if event_type in {"dynamic_task_increase", "task_increase", "increase_tasks"}:
        return "task_increase"
    if event_type in {"agent_loss", "loss_agents", "uav_loss"}:
        return "agent_loss"
    raise ValueError(f"不支持的统一事件类型: {event_type}")


def _build_events_from_scenario(args, assignment_override, scenario_payload):
    events = []
    raw_events = scenario_payload.get("events") if isinstance(scenario_payload, dict) else None
    if isinstance(raw_events, list) and raw_events:
        for index, event in enumerate(raw_events):
            if not isinstance(event, dict):
                raise ValueError(f"events[{index}] 必须是 JSON 对象。")
            normalized = dict(event)
            normalized["type"] = _normalize_event_type(normalized.get("type"))
            normalized["step"] = int(normalized.get("step", normalized.get("trigger_step", normalized.get("loss_step", 0))))
            normalized["triggered"] = False
            events.append(normalized)
    else:
        dynamic_event = scenario_payload.get("dynamic_task_increase", {}) if isinstance(scenario_payload, dict) else {}
        if not isinstance(dynamic_event, dict):
            dynamic_event = {}
        agent_loss_event = scenario_payload.get("agent_loss", {}) if isinstance(scenario_payload, dict) else {}
        if not isinstance(agent_loss_event, dict):
            agent_loss_event = {}

        if dynamic_event:
            events.append({
                "type": "task_increase",
                "step": int(assignment_override.get("trigger_step", dynamic_event.get("trigger_step", args.task_increase_step))),
                "initial_task_ids": dynamic_event.get("initial_task_ids"),
                "injected_task_ids": dynamic_event.get("injected_task_ids"),
                "triggered": False,
            })
        if agent_loss_event:
            events.append({
                "type": "agent_loss",
                "step": int(assignment_override.get("loss_step", agent_loss_event.get("loss_step", args.agent_loss_step))),
                "lost_agents": agent_loss_event.get("lost_agents"),
                "triggered": False,
            })

    if not events:
        events.extend([
            {
                "type": "task_increase",
                "step": int(args.task_increase_step),
                "injected_task_ids": None,
                "triggered": False,
            },
            {
                "type": "agent_loss",
                "step": int(args.agent_loss_step),
                "lost_agents": [item.strip() for item in args.lost_agents.split(",") if item.strip()],
                "triggered": False,
            },
        ])

    events.sort(key=lambda item: (int(item["step"]), 0 if item["type"] == "task_increase" else 1))
    _assert_no_simultaneous_event_types(events)
    return events


def _assert_no_simultaneous_event_types(events):
    event_types_by_step = {}
    for event in events:
        step = int(event.get("step", 0))
        event_types_by_step.setdefault(step, set()).add(str(event.get("type")))
    conflicts = {
        step: sorted(event_types)
        for step, event_types in event_types_by_step.items()
        if len(event_types) > 1
    }
    assert not conflicts, f"同一时刻出现多类突发状况: {conflicts}"


def _assert_points_outside_obstacles(env, scenario_payload, args, task_points):
    obstacle_payloads = _scenario_obstacle_payloads(scenario_payload)
    scenario_obstacles = build_obstacles_from_xy(env, obstacle_payloads, args) if obstacle_payloads else []
    original_obstacles = list(getattr(env, "obstacles", []))
    try:
        env.obstacles = list(scenario_obstacles)

        def _point_inside_configured_obstacle(position):
            return any(
                obstacle.contains(position[0], position[1], position[2])
                for obstacle in scenario_obstacles
            )

        def _point_below_terrain_safe_height(position):
            terrain = getattr(env, "terrain", None)
            if terrain is None or not getattr(terrain, "enabled", False):
                return False
            surface_height = float(env._terrain_surface_height(position[0], position[1]))
            min_clearance = float(getattr(terrain, "min_clearance", 0.0))
            return float(position[2]) < surface_height + min_clearance - 1e-6

        invalid_obstacle_starts = []
        invalid_terrain_starts = []
        for agent, position in getattr(env, "agent_positions", {}).items():
            position = np.asarray(position, dtype=np.float32)
            if _point_inside_configured_obstacle(position):
                invalid_obstacle_starts.append(str(agent))
            if _point_below_terrain_safe_height(position):
                invalid_terrain_starts.append(str(agent))

        invalid_obstacle_tasks = []
        invalid_terrain_tasks = []
        for index, position in enumerate(task_points):
            position = np.asarray(position, dtype=np.float32)
            task_id = f"task_{index + 1:02d}"
            if _point_inside_configured_obstacle(position):
                invalid_obstacle_tasks.append(task_id)
            if _point_below_terrain_safe_height(position):
                invalid_terrain_tasks.append(task_id)
    finally:
        env.obstacles = original_obstacles

    assert not invalid_obstacle_starts, f"起始点落在圆柱/半球障碍物内部: {invalid_obstacle_starts}"
    assert not invalid_obstacle_tasks, f"目标点落在圆柱/半球障碍物内部: {invalid_obstacle_tasks}"
    assert not invalid_terrain_starts, f"起始点低于地形安全高度: {invalid_terrain_starts}"
    assert not invalid_terrain_tasks, f"目标点低于地形安全高度: {invalid_terrain_tasks}"


def _active_task_ids(state):
    return [
        str(task_id)
        for task_id, task in state["tasks"].items()
        if task.get("active", True) and not task.get("completed", False)
    ]


def _collect_unassigned_active_tasks(state, future_inactive_agents=None):
    future_inactive_agents = {str(agent) for agent in (future_inactive_agents or set())}
    pending = []
    for task_id, task in state["tasks"].items():
        if task.get("completed", False) or not task.get("active", True):
            continue
        active_agents = [
            str(agent)
            for agent in task.get("agents", [])
            if str(agent) not in future_inactive_agents
        ]
        if not active_agents:
            pending.append(str(task_id))
    return pending


def build_state(env, args, assignment_override, scenario_payload=None):
    agent_names = [str(agent) for agent in env.possible_agents]
    scenario_payload = scenario_payload or {}
    provider_assignment_override = _provider_only_assignment_override(assignment_override)
    existing_positions = [
        np.asarray(env.agent_positions[agent], dtype=np.float32)
        for agent in agent_names
        if agent in env.agent_positions
    ]
    task_points = resolve_task_points(
        env,
        args,
        scenario_payload,
        existing_positions=existing_positions,
        count=args.task_count,
    )
    events = _build_events_from_scenario(args, assignment_override, scenario_payload)
    _assert_points_outside_obstacles(env, scenario_payload, args, task_points)
    provider_task_positions = {
        f"task_{idx + 1:02d}": np.asarray(point, dtype=np.float32).copy()
        for idx, point in enumerate(task_points)
    }
    plan = resolve_assignment_plan(
        agent_names=agent_names,
        task_count=args.task_count,
        assignment_override=provider_assignment_override,
        default_task_spec_builder=_default_task_specs,
        assignment_provider=getattr(args, "_assignment_provider", None),
        provider_context={
            "env": env,
            "args": args,
            "scenario_payload": scenario_payload,
            "task_positions": provider_task_positions,
            "phase": "initial",
            "state": None,
            "event": {
                "type": "initial",
                "scenario_name": "unified_events",
            },
            "scenario_name": "unified_events",
        },
    )
    provider_payload = plan.get("provider_payload", {})
    if not provider_payload or (
        provider_payload.get("task_specs") is None
        and provider_payload.get("agent_queues") is None
    ):
        raise ValueError("assignment_provider 未返回有效分配方案，unified_events 不再使用默认固定分配策略。")

    task_specs = plan["task_specs"]
    tasks = build_tasks_from_specs(provider_task_positions, task_specs)
    all_task_ids = list(tasks.keys())
    first_task_increase = next((event for event in events if event["type"] == "task_increase"), {})
    initial_task_ids = assignment_override.get("initial_task_ids")
    if initial_task_ids is None:
        initial_task_ids = first_task_increase.get("initial_task_ids")
    if initial_task_ids is None:
        dynamic_event = scenario_payload.get("dynamic_task_increase", {})
        initial_task_ids = dynamic_event.get("initial_task_ids") if isinstance(dynamic_event, dict) else None
    if initial_task_ids is None:
        initial_count = max(min(int(getattr(args, "initial_task_count", len(all_task_ids))), len(all_task_ids)), 0)
        initial_task_ids = all_task_ids[:initial_count]
    initial_task_ids = [str(task_id) for task_id in initial_task_ids if str(task_id) in tasks]

    for task_id, task in tasks.items():
        task["active"] = str(task_id) in set(initial_task_ids)

    agent_queues = filter_agent_queues(agent_names, plan["agent_queues"], initial_task_ids)
    agent_queues = normalize_agent_queues(agent_names, agent_queues)
    sync_task_assignments_from_queues({"tasks": tasks, "agent_queues": agent_queues}, agent_names=agent_names)
    attach_collaborative_slot_targets(env, tasks, args=args, scenario_payload=scenario_payload)

    def _print_summary():
        print("统一场景初始分配：")
        print(f"  初始任务: {initial_task_ids}")
        print(f"  事件队列: {[{'type': e['type'], 'step': e['step']} for e in events]}")
        print_agent_task_sequences(
            state,
            title="  当前无人机任务序列：",
            agent_names=agent_names,
            include_inactive=True,
        )

    state = {
        "tasks": tasks,
        "agent_queues": agent_queues,
        "agent_types": dict(provider_payload.get("_platform_types", {})),
        "inactive_agents": set(),
        "collab_arrived_agents": {},
        "event_log": [],
        "events": events,
        "initial_task_ids": list(initial_task_ids),
        "auto_complete_unassigned_tasks": False,
        "_args": args,
        "_scenario_payload": dict(scenario_payload or {}),
        "_assignment_override": provider_assignment_override,
        "print_summary": _print_summary,
    }
    return state


def _resolve_external_replan_queues(step, env, state, event_type, event_payload):
    args = state.get("_args")
    assignment_provider = getattr(args, "_assignment_provider", None) if args is not None else None
    provider_payload = call_assignment_provider(
        assignment_provider,
        agent_names=env.possible_agents,
        task_count=len(state.get("tasks", {})),
        assignment_override=state.get("_assignment_override", {}),
        provider_context={
            "env": env,
            "args": args,
            "scenario_payload": state.get("_scenario_payload", {}),
            "task_positions": {
                str(task_id): task["position"]
                for task_id, task in state.get("tasks", {}).items()
                if isinstance(task, dict) and "position" in task
            },
            "phase": "replan",
            "state": state,
            "event": {
                "type": str(event_type),
                "step": int(step),
                **dict(event_payload or {}),
            },
            "scenario_name": "unified_events",
        },
    )
    return resolve_agent_queues_from_provider_payload(
        env.possible_agents,
        provider_payload,
        allowed_task_ids=_active_task_ids(state),
        preserve_collaborative_tasks=True,
    )


def _apply_task_increase_event(step, env, state, event):
    all_task_ids = list(state["tasks"].keys())
    injected_task_ids = event.get("injected_task_ids")
    if injected_task_ids is None:
        injected_task_ids = [
            task_id
            for task_id in all_task_ids
            if not state["tasks"][task_id].get("active", True)
        ]
    injected_task_ids = [str(task_id) for task_id in injected_task_ids if str(task_id) in state["tasks"]]
    reassignment_before = {
        str(agent): [str(task_id) for task_id in queue]
        for agent, queue in state.get("agent_queues", {}).items()
    }
    for task_id in injected_task_ids:
        state["tasks"][task_id]["active"] = True

    provider_agent_queues = _resolve_external_replan_queues(
        step,
        env,
        state,
        "task_increase",
        {"activated_task_ids": list(injected_task_ids)},
    )
    if provider_agent_queues is None:
        raise ValueError("assignment_provider 未返回统一场景任务突增后的重分配方案。")

    state["agent_queues"] = normalize_agent_queues(env.possible_agents, provider_agent_queues)
    apply_active_agent_queue_mask(env.possible_agents, state)
    sync_task_assignments_from_queues(state, agent_names=env.possible_agents)
    attach_collaborative_slot_targets(env, state["tasks"], args=state.get("_args"), scenario_payload=state.get("_scenario_payload"))

    missing = _collect_unassigned_active_tasks(state, state.get("inactive_agents", set()))
    if missing:
        raise ValueError("assignment_provider 未覆盖统一场景中的活跃任务: " + ", ".join(missing))

    state["event_log"].append({
        "type": "task_increase",
        "step": int(step),
        "activated_tasks": list(injected_task_ids),
    })
    state["last_reassignment_panel"] = {
        "step": int(step),
        "before": reassignment_before,
        "after": {
            str(agent): [str(task_id) for task_id in queue]
            for agent, queue in state.get("agent_queues", {}).items()
        },
    }
    print(f"Step {step} | sim_time {format_sim_time(step, state):.2f}s: 新增任务已激活 -> {injected_task_ids}")


def _apply_agent_loss_event(step, env, state, event):
    lost_agents = [str(agent) for agent in event.get("lost_agents", []) if str(agent) in env.possible_agents]
    if not lost_agents:
        lost_agents = [item.strip() for item in state.get("_args").lost_agents.split(",") if item.strip()]
    lost_agents = [agent for agent in lost_agents if agent in env.possible_agents]
    if not lost_agents:
        return

    # 损失无人机虽然不再参与任务分配，但仍然需要保留在渲染元数据中，
    # 否则可视化只能看到它被移出活动队列，看不到事故发生位置。
    state["loss_triggered"] = True
    state["lost_agents"] = _dedupe_task_ids(list(state.get("lost_agents", [])) + lost_agents)
    state["damaged_agents"] = _dedupe_task_ids(list(state.get("damaged_agents", [])) + lost_agents)

    future_inactive_agents = set(state.get("inactive_agents", set())) | set(lost_agents)
    remaining_tasks = []
    for agent in lost_agents:
        queue = state["agent_queues"].get(agent, [])
        for task_id in queue:
            task = state["tasks"].get(task_id)
            if task is not None and task.get("active", True) and not task.get("completed", False):
                remaining_tasks.append(task_id)
        state["agent_queues"][agent] = []
        state["inactive_agents"].add(agent)
    remaining_tasks.extend(_collect_unassigned_active_tasks(state, future_inactive_agents))
    remaining_tasks = _dedupe_task_ids(remaining_tasks)

    provider_agent_queues = _resolve_external_replan_queues(
        step,
        env,
        state,
        "agent_loss",
        {
            "lost_agents": list(lost_agents),
            "remaining_task_ids": list(remaining_tasks),
        },
    )
    if provider_agent_queues is None:
        raise ValueError("assignment_provider 未返回统一场景无人机损失后的重分配方案。")

    state["agent_queues"] = normalize_agent_queues(env.possible_agents, provider_agent_queues)
    sync_task_assignments_from_queues(state, agent_names=env.possible_agents)
    attach_collaborative_slot_targets(env, state["tasks"], args=state.get("_args"), scenario_payload=state.get("_scenario_payload"))
    missing = _collect_unassigned_active_tasks(state, state.get("inactive_agents", set()))
    if missing:
        raise ValueError("assignment_provider 未覆盖无人机损失后的活跃任务: " + ", ".join(missing))

    state["event_log"].append({
        "type": "agent_loss",
        "step": int(step),
        "lost_agents": list(lost_agents),
        "reassigned_tasks": list(remaining_tasks),
    })
    print(f"Step {step} | sim_time {format_sim_time(step, state):.2f}s: 无人机损失 -> {lost_agents}")


def on_post_step(step, env, state):
    pending_events = [
        event
        for event in state.get("events", [])
        if not event.get("triggered", False) and int(event.get("step", 0)) <= int(step)
    ]
    if not pending_events:
        return

    for event in pending_events:
        event["triggered"] = True
        if event["type"] == "task_increase":
            _apply_task_increase_event(step, env, state, event)
        elif event["type"] == "agent_loss":
            _apply_agent_loss_event(step, env, state, event)
        else:
            raise ValueError(f"不支持的统一事件类型: {event['type']}")

    state["agent_queues"] = normalize_agent_queues(env.possible_agents, state["agent_queues"])
    apply_active_agent_queue_mask(env.possible_agents, state)
    sync_task_assignments_from_queues(state, agent_names=env.possible_agents)
    refresh_agent_targets(env, state)
    print_agent_task_sequences(
        state,
        title="统一事件触发后无人机任务序列：",
        agent_names=env.possible_agents,
        include_inactive=True,
    )


def is_complete(step, env, state):
    if any(not event.get("triggered", False) for event in state.get("events", [])):
        return False
    return scenario_is_complete(state)


def main():
    parser = build_base_parser("协同任务 + 无人机损失 + 动态任务增加统一场景测试")
    parser.add_argument("--initial_task_count", type=int, default=10, help="未在 JSON 指定 initial_task_ids 时使用")
    parser.add_argument("--task_increase_step", type=int, default=300, help="未在 JSON 指定任务增加事件时使用")
    parser.add_argument("--agent_loss_step", type=int, default=450, help="未在 JSON 指定无人机损失事件时使用")
    parser.add_argument("--lost_agents", type=str, default="agent_6,agent_7", help="未在 JSON 指定 lost_agents 时使用")
    args = finalize_args(parser)
    scenario_common.promote_completed_tasks = scenario_common.promote_collaborative_completed_tasks
    run_task_scenario(
        args,
        "unified_events",
        build_state,
        on_post_step=on_post_step,
        is_complete_fn=is_complete,
    )


if __name__ == "__main__":
    main()
