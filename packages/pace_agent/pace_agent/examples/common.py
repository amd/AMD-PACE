# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from pace_agent.registry import call_op as op  # noqa: F401 - examples call ops by name


def query_of(task, default):
    return (task or {}).get("query") or default


def reason(llm, context, question):
    return llm.complete(
        [
            {"role": "system", "content": "Answer using only the context. Be concise."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
    )
