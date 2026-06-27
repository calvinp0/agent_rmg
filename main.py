from openai import OpenAI


DEFAULT_MAX_TOKENS = 512
SHORT_MAX_TOKENS = 256
LONG_MAX_TOKENS = 1536
CODE_MAX_TOKENS = 2048
MAX_AUTO_CONTINUES = 3

DEBUG = False
SHOW_STATS = False


client = OpenAI(
    base_url = "http://127.0.0.1:8080/v1",
    api_key="not-needed"
)

messages = [
    {"role":
                "system",
     "content": (
                "You are a helpful local coding assistant. "
                "Be concise. Default to 6 sentences or fewer. "
                "Do not invent codebase details. If you need to inspect files, say so."
                )},
    # {"role": "user", "content": "Explain what is Reaction Mechanism Generator (RMG)"}
]

# response = client.chat.completions.create(
#     model="qwen35",
#     messages=messages,
#     temperature=0.2,
#     max_tokens=512
# )


# msg = response.choices[0].message

# print("\nASSISTANT:")
# print(msg.content)

# print("\nRAW USAGE:")
# print(response.usage)

# if hasattr(response, "timings"):
#     print("\nTIMINGS:")
#     print(response.timings)

###

def parse_user_mode(user_input: str) -> tuple[str, int]:
    text = user_input.strip()

    if not text.startswith("/"):
        return text, DEFAULT_MAX_TOKENS

    parts = text.split(maxsplit=1)
    command = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if command == "/short":
        return rest, SHORT_MAX_TOKENS

    if command == "/long":
        return rest, LONG_MAX_TOKENS

    if command == "/code":
        return rest, CODE_MAX_TOKENS

    return text, DEFAULT_MAX_TOKENS



while True:
    user_input = input("\nYou: ")
    if user_input.strip().lower() in ['exit', 'quit', 'bye']:
        print("Goodbye!")
        break

    if not user_input.strip():
        continue

    # Where we process the user's input if they request short/long/code or default
    user_input, max_tokens = parse_user_mode(user_input)



    messages.append({"role": "user", "content": user_input})
    processing = True
    auto_continues = 0

    while processing:
        assistant_parts = []
        final_usage = None
        final_timings = None
        finish_reason = None

        if auto_continues == 0:
            print("\nChatbot: ", end="", flush=True)
        else:
            print("", end="", flush=True)

        stream = client.chat.completions.create(
            model="qwen35",
            messages=messages,
            temperature=0.2,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )

        for chunk in stream:
            if chunk.usage is not None:
                final_usage = chunk.usage

            if chunk.model_extra and "timings" in chunk.model_extra:
                final_timings = chunk.model_extra["timings"]

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason

            delta = choice.delta
            text = delta.content or ""

            if text:
                print(text, end="", flush=True)
                assistant_parts.append(text)

        assistant_content = "".join(assistant_parts)
        messages.append({"role": "assistant", "content": assistant_content})

        print()

        if SHOW_STATS and final_usage:
            print(
                f"\n📊 [Context Size: {final_usage.total_tokens} tokens] "
                f"(Input: {final_usage.prompt_tokens} | "
                f"Output: {final_usage.completion_tokens} | "
                f"Finish: {finish_reason})"
            )

        if SHOW_STATS and final_timings:
            tok_s = final_timings.get("predicted_per_second")
            if tok_s is not None:
                print(f"⚡ {tok_s:.2f} tok/s")

        if finish_reason == "length" and auto_continues < MAX_AUTO_CONTINUES:
            auto_continues += 1

            if DEBUG:
                print(f"\n[Auto-continuing {auto_continues}/{MAX_AUTO_CONTINUES} because response hit token limit...]")

            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Continue exactly where you stopped. "
                        "Do not restart. Do not repeat previous text."
                    ),
                }
            )

            processing = True
        else:
            if finish_reason == "length" and DEBUG:
                print("\n[Stopped auto-continuing because max auto-continues was reached.]")

            continued = auto_continues > 0
            if continued and DEBUG:
                print(f"\n[Completed after {auto_continues + 1} streamed chunks.]")

            processing = False
