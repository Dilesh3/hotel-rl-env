"""The environment's chat protocol: the day rules a chat model plays under (`HotelChatEnv`), the
morning context, the memory tools and text tool-call parsing. Trainers, the runner, `play` and the
viewer all use it; `llm/` holds only what talks to a model (backends and the runner loop).
"""

from hotel_rl_env.chat.chat_env import CallResult, ChatStep, HotelChatEnv

__all__ = ["CallResult", "ChatStep", "HotelChatEnv"]
