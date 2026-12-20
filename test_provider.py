import asyncio
import sys
sys.path.insert(0, r'E:\EVARIS\EVARIS')

from providers.llm_openai import OpenAICompatLLM

provider = OpenAICompatLLM({
    'base_url': 'http://127.0.0.1:8080/v1',
    'model': 'evaris-local',
    'max_tools': '14',
    'max_tool_chars': '12000',
    'tools': True,
})

tools = [{
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'Get the current weather for a city',
        'parameters': {
            'type': 'object',
            'properties': {'city': {'type': 'string'}},
            'required': ['city']
        }
    }
}]

messages = [{'role': 'user', 'content': 'What is the weather like in San Francisco?'}]

async def test():
    print('=== Test 1: complete() with tool ===')
    text, tool_calls = provider.complete(messages, tools)
    print(f'Text: {repr(text)}')
    print(f'Tool calls: {tool_calls}')
    print(f'SUCCESS: {bool(tool_calls)}')

    print()
    print('=== Test 2: streaming chat() ===')
    chunks = []
    async for ev in provider.chat(messages, tools, stream=True):
        if 'text' in ev:
            chunks.append(ev['text'])
            print(f'  text: {repr(ev["text"])}')

    full = ''.join(chunks)
    print(f'Full: {repr(full)}')

    # Get tool calls from streaming
    print('Getting tool calls from streaming...')
    async for ev in provider.chat(messages, tools, stream=True):
        if 'tool_calls' in ev:
            print(f'  tool_calls found: {ev["tool_calls"]}')
            break

    print()
    print('=== Test 3: short reply ===')
    messages2 = [{'role': 'user', 'content': 'Reply with exactly: OK'}]
    async for ev in provider.chat(messages2, None, stream=True):
        if 'text' in ev:
            print(f'  text: {repr(ev["text"])}')
        if 'tool_calls' in ev:
            print(f'  tool_calls: {ev["tool_calls"]}')

    # Reasoning model test
    print()
    print('=== Test 4: reasoning model ===')
    messages3 = [{'role': 'user', 'content': 'What is 2+2?'}]
    async for ev in provider.chat(messages3, None, stream=True):
        if 'text' in ev:
            print(f'  text: {repr(ev["text"])}')
        if 'tool_calls' in ev:
            print(f'  tool_calls: {ev["tool_calls"]}')
        # Check if there's reasoning hidden in the text
        if 'think' in ev.get('text', '').lower():
            print(f'  (reasoning content present in text)')

asyncio.run(test())
