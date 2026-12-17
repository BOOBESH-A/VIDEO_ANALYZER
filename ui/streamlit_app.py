"""Streamlit UI for Multi-Video Context Understanding (MVCU).

Run: streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import time
from typing import Any, Dict, List

import requests
import streamlit as st

API_URL = os.getenv("MVCU_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="MVCU - Multi-Video Context Understanding", layout="wide")
st.title("Multi-Video Context Understanding (MVCU)")
st.caption("Evidence-grounded explanations and chat with timestamped source clips and NLI verification")


def _api_get(path: str) -> Any:
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            r = requests.get(
                f"{API_URL}{path}",
                headers={"Connection": "close"},
                timeout=30,
            )
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def _fmt_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def _clean_filename_title(filename: str) -> str:
    return Path(filename).stem.replace("_", " ").strip() or filename


def _verdict_badge(verdict: str | None, conf: float | None) -> str:
    c = f" ({conf:.0%})" if conf is not None else ""
    if verdict == "supported":
        return f":green[Verified{c}]"
    if verdict == "partially_supported":
        return f":orange[Partially Verified{c}]"
    if verdict == "unsupported":
        return f":red[Unsupported{c}]"
    return ":gray[Unverified]"


# Load current state from backend.
try:
    videos: List[Dict[str, Any]] = _api_get("/videos")
    groups: List[Dict[str, Any]] = _api_get("/groups")
    job_state: Dict[str, Any] = _api_get("/analyze/status")
except Exception as exc:
    st.warning(f"Connect to FastAPI backend at `{API_URL}` (`python -m uvicorn app.main:app --reload`). Error: {exc}")
    st.stop()

video_map = {v["id"]: v for v in videos}
active_video_ids = [v["id"] for v in videos if v.get("status") != "failed"]

# 1. Sidebar: Upload & Pipeline Trigger
with st.sidebar:
    st.header("1. Upload Videos")
    uploaded = st.file_uploader(
        "Select multiple videos",
        type=["mp4", "mkv", "mov", "avi", "webm", "m4v"],
        accept_multiple_files=True,
    )
    if st.button("Upload to Backend", disabled=not uploaded):
        files = [("files", (f.name, f.getvalue(), "application/octet-stream")) for f in uploaded]
        try:
            resp = requests.post(f"{API_URL}/upload", files=files, timeout=300)
            resp.raise_for_status()
            st.success(f"Uploaded {len(resp.json())} file(s).")
            st.rerun()
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    st.divider()
    st.header("2. Run Analysis")
    selectable_ids = [v["id"] for v in videos if v.get("duration") is not None]
    selected_for_run = st.multiselect(
        "Videos to analyze",
        options=selectable_ids,
        default=selectable_ids,
        format_func=lambda vid: f"{vid} — {video_map[vid]['filename'][:32]}",
    )

    if st.button("Analyze Selected Videos", type="primary", disabled=not selected_for_run):
        try:
            resp = requests.post(
                f"{API_URL}/analyze",
                json={"video_ids": selected_for_run},
                timeout=30,
            )
            resp.raise_for_status()
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to start analysis: {exc}")

if job_state.get("status") == "running":
    st.info(f"Analysis running: {job_state.get('message', 'Working...')}")
    time.sleep(2.0)
    st.rerun()
elif job_state.get("status") == "error":
    st.error(f"Last analysis error: {job_state.get('error')}")

# Video Status Table with Delete button
with st.expander(f"Uploaded Videos & Processing Status ({len(videos)})", expanded=not groups):
    if not videos:
        st.info("Upload videos from the sidebar to begin.")
    else:
        for v in videos:
            cols = st.columns([1.5, 3.5, 1.8, 1.5, 3.0, 1.0])
            cols[0].write(f"**{v['id']}**")
            cols[1].write(v["filename"])
            cols[2].write(f"`{v['status']}`")
            speech_lbl = (
                "no speech" if v.get("has_speech") is False else ("speech" if v.get("has_speech") else "-")
            )
            cols[3].write(speech_lbl)
            cols[4].write(v.get("error") or (f"{v['duration']:.1f}s" if v.get("duration") else ""))
            if cols[5].button("Delete", key=f"del_{v['id']}"):
                requests.delete(f"{API_URL}/videos/{v['id']}", timeout=15)
                st.rerun()

if not groups and not active_video_ids:
    st.stop()

tab_explain, tab_chat = st.tabs(["Explanations & Groups", "Ask Videos (Chat)"])

# ---------------------------------------------------------------------------
# Tab 1: Explanations & Groups
# ---------------------------------------------------------------------------
with tab_explain:
    if not groups:
        st.info("Run analysis from the sidebar to generate group explanations.")
    else:
        group_labels = {
            g["id"]: (
                _clean_filename_title(video_map[g["video_ids"][0]]["filename"])
                if len(g["video_ids"]) == 1 and g["video_ids"][0] in video_map
                else f"Group {g['id']} ({len(g['video_ids'])} videos: {', '.join(g['video_ids'])})"
            )
            for g in groups
        }
        selected_gid = st.selectbox(
            "Select Topic Group",
            options=list(group_labels.keys()),
            format_func=lambda k: group_labels[k],
        )

        detail = _api_get(f"/groups/{selected_gid}")
        grp = detail["group"]
        exp = detail.get("explanation")
        grp_rels = detail.get("relationships", [])

        if len(grp["video_ids"]) > 1:
            badge_cols = st.columns(3)
            if grp.get("order"):
                badge_cols[0].success(f"Sequence Order: {' -> '.join(grp['order'])}")
            else:
                badge_cols[0].warning("Sequence Order: ORDER UNCERTAIN")
            oc = grp.get("order_confidence")
            badge_cols[1].metric("Order Confidence", f"{oc:.2f}" if oc is not None else "N/A")
            badge_cols[2].metric("Videos in Group", len(grp["video_ids"]))

        if grp_rels:
            with st.expander("Detected Relationships Between Videos", expanded=False):
                for r in grp_rels:
                    st.markdown(
                        f"- **{r['video_a']} <-> {r['video_b']}**: `{r['type']}` "
                        f"(confidence: `{r['confidence']:.2f}`) — {r.get('rationale', '')}"
                    )

        if "jump_video_id" not in st.session_state or st.session_state["jump_video_id"] not in grp["video_ids"]:
            st.session_state["jump_video_id"] = grp["video_ids"][0]
            st.session_state["jump_time"] = 0

        left_col, right_col = st.columns([1.25, 1.0])

        with left_col:
            default_title = (
                _clean_filename_title(video_map[grp["video_ids"][0]]["filename"])
                if grp["video_ids"] and grp["video_ids"][0] in video_map
                else f"Group {selected_gid}"
            )
            content_title = (exp.get("title") if exp else "") or default_title
            st.header(content_title)

            if not exp or not exp.get("claims"):
                st.info(exp.get("text") if exp else "No explanation generated yet for this group.")
            else:
                if exp.get("regenerated"):
                    st.caption("Automatically refined after NLI verification removed unsupported points.")
                if exp.get("note"):
                    st.caption(exp["note"])

                multi_video = len(grp["video_ids"]) > 1
                sections: "OrderedDict[str, List[tuple[int, Dict[str, Any]]]]" = OrderedDict()
                for idx, claim in enumerate(exp["claims"]):
                    sec = (claim.get("section") or "Key Takeaways").strip()
                    sections.setdefault(sec, []).append((idx, claim))

                for sec_name, items in sections.items():
                    st.subheader(sec_name)
                    for idx, claim in items:
                        badge = _verdict_badge(claim.get("verdict"), claim.get("confidence"))
                        st.markdown(f"- {claim['text']}  {badge}")
                        cites = claim.get("citations", [])[:3]
                        if cites:
                            btn_cols = st.columns(len(cites))
                            for c_i, src in enumerate(cites):
                                ts_span = f"{_fmt_ts(src['start'])}–{_fmt_ts(src['end'])}"
                                prefix = f"{src['video_id']} · " if multi_video else ""
                                label = f"▶ {prefix}{ts_span}"
                                if btn_cols[c_i].button(label, key=f"jump_{selected_gid}_{idx}_{c_i}"):
                                    st.session_state["jump_video_id"] = src["video_id"]
                                    st.session_state["jump_time"] = int(src["start"])

                if exp.get("flagged_claims"):
                    with st.expander(f"Verification Notes ({len(exp['flagged_claims'])} flagged/removed)"):
                        for fc in exp["flagged_claims"]:
                            st.markdown(
                                f"- {fc['text']} — {_verdict_badge(fc.get('verdict'), fc.get('confidence'))}"
                            )

        with right_col:
            st.subheader("Video Player")
            if len(grp["video_ids"]) > 1:
                chosen_vid = st.selectbox(
                    "Active Video",
                    options=grp["video_ids"],
                    index=grp["video_ids"].index(st.session_state["jump_video_id"]),
                    format_func=lambda vid: f"{vid} ({video_map.get(vid, {}).get('filename', vid)})",
                )
                if chosen_vid != st.session_state["jump_video_id"]:
                    st.session_state["jump_video_id"] = chosen_vid
                    st.session_state["jump_time"] = 0
            else:
                chosen_vid = grp["video_ids"][0]
                st.caption(video_map.get(chosen_vid, {}).get("filename", chosen_vid))

            jump_t = int(st.session_state.get("jump_time", 0))
            st.caption(f"Playing from `{_fmt_ts(jump_t)}`")
            st.video(f"{API_URL}/videos/{chosen_vid}/media", start_time=jump_t)


# ---------------------------------------------------------------------------
# Tab 2: Evidence-Grounded Chatbot
# ---------------------------------------------------------------------------
with tab_chat:
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "chat_jump_video_id" not in st.session_state or st.session_state["chat_jump_video_id"] not in video_map:
        st.session_state["chat_jump_video_id"] = active_video_ids[0] if active_video_ids else None
        st.session_state["chat_jump_time"] = 0

    ctrl_cols = st.columns([1.2, 1.5, 1.0, 1.0, 1.0, 0.8])
    scope = ctrl_cols[0].selectbox(
        "Scope",
        options=["all", "group", "video"],
        format_func=lambda s: {"all": "All videos", "group": "One group", "video": "One video"}[s],
    )
    scope_id = None
    if scope == "group":
        if groups:
            scope_id = ctrl_cols[1].selectbox(
                "Target Group",
                options=[g["id"] for g in groups],
                format_func=lambda gid: f"{gid}",
            )
        else:
            ctrl_cols[1].warning("No groups yet")
    elif scope == "video":
        if active_video_ids:
            scope_id = ctrl_cols[1].selectbox(
                "Target Video",
                options=active_video_ids,
                format_func=lambda vid: f"{vid} — {video_map[vid]['filename'][:26]}",
            )
        else:
            ctrl_cols[1].warning("No videos yet")
    else:
        ctrl_cols[1].caption(f"Searching across {len(active_video_ids)} video(s)")

    look_closer = ctrl_cols[2].checkbox("Look closer (1–2 fps)", value=False)
    deep_search = ctrl_cols[3].checkbox("Deep search (1 fps sweep)", value=False)
    verify_chat = ctrl_cols[4].checkbox("Verify claims", value=True)
    if ctrl_cols[5].button("Clear chat"):
        st.session_state["chat_messages"] = []
        st.rerun()

    if deep_search:
        st.warning("Deep search sweeps entire video(s) at 1 fps in batches with Qwen3-VL and is slow.")

    chat_left, chat_right = st.columns([1.25, 1.0])

    with chat_left:
        for m_idx, msg in enumerate(st.session_state["chat_messages"]):
            with st.chat_message(msg["role"]):
                if msg.get("standalone_question") and msg["standalone_question"] != msg.get("raw_question"):
                    st.caption(f"Searched for: _{msg['standalone_question']}_")
                if msg.get("warning"):
                    st.warning(msg["warning"])
                st.write(msg["content"])

                claims = msg.get("claims", [])
                if claims and any(c.get("verdict") for c in claims):
                    for c in claims:
                        st.caption(f"• {c['text']} — {_verdict_badge(c.get('verdict'), c.get('confidence'))}")

                cites = msg.get("citations", [])
                if cites:
                    b_cols = st.columns(min(4, len(cites)))
                    for c_i, src in enumerate(cites[:8]):
                        lbl = f"▶ {src['video_id']} · {_fmt_ts(src['start'])}–{_fmt_ts(src['end'])}"
                        if b_cols[c_i % min(4, len(cites))].button(lbl, key=f"chat_jump_{m_idx}_{c_i}"):
                            st.session_state["chat_jump_video_id"] = src["video_id"]
                            st.session_state["chat_jump_time"] = int(src["start"])

        user_prompt = st.chat_input("Ask a question about the uploaded videos (e.g. 'What happens at 1:30?')")
        if user_prompt:
            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["chat_messages"][-6:]
            ]
            st.session_state["chat_messages"].append({"role": "user", "content": user_prompt})
            with st.spinner("Searching video evidence..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/chat",
                        json={
                            "question": user_prompt,
                            "scope": scope,
                            "scope_id": scope_id,
                            "history": history_payload,
                            "look_closer": look_closer,
                            "deep_search": deep_search,
                            "verify": verify_chat,
                        },
                        headers={"Connection": "close"},
                        timeout=600,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": data["answer"],
                            "raw_question": user_prompt,
                            "standalone_question": data.get("standalone_question"),
                            "claims": data.get("claims", []),
                            "citations": data.get("citations", []),
                            "warning": data.get("warning"),
                        }
                    )
                    if data.get("citations"):
                        first_src = data["citations"][0]
                        st.session_state["chat_jump_video_id"] = first_src["video_id"]
                        st.session_state["chat_jump_time"] = int(first_src["start"])
                except Exception as exc:
                    st.session_state["chat_messages"].append(
                        {"role": "assistant", "content": f"Chat request failed: {exc}"}
                    )
            st.rerun()

    with chat_right:
        st.subheader("Cited Clip Player")
        cvid = st.session_state.get("chat_jump_video_id")
        if cvid and cvid in video_map:
            ctime = int(st.session_state.get("chat_jump_time", 0))
            st.caption(f"{video_map[cvid]['filename']} — starting at `{_fmt_ts(ctime)}`")
            st.video(f"{API_URL}/videos/{cvid}/media", start_time=ctime)
        else:
            st.info("Upload and select a video to play cited timestamps.")
