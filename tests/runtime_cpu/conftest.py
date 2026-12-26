# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock

import pytest
import torch  # noqa: F401  # Initialise the pinned ROCm SDK before vLLM loads a second COMGR.
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest


@pytest.fixture
def mock_request():
    req = MagicMock(spec=ChatCompletionRequest)
    req.tools = []
    req.tool_choice = "auto"
    req.include_reasoning = True
    return req
