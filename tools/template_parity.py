#!/usr/bin/env python3
"""Compares the server's chat rendering (POST /apply-template) with the GGUF chat template run through jinja2.

usage: template_parity.py MODEL.gguf [http://127.0.0.1:8080]
needs jinja2: nix-shell -p 'python3.withPackages (p: [p.jinja2])'
"""
import json, sys, urllib.request

import jinja2
from jinja2.ext import Extension
from jinja2 import nodes

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import gguf_dump


class GenerationExt(Extension):   # transformers' {% generation %} block: renders its body unchanged
    tags = {'generation'}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def tojson(x, indent=None, separators=None, sort_keys=False):   # transformers' tojson (no HTML escaping)
    return json.dumps(x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)


tools = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather for a city',
          'parameters': {'type': 'object', 'required': ['city'], 'properties': {'city': {'type': 'string'}, 'unit': {'enum': ['c', 'f']}}}}},
         {'type': 'function', 'function': {'name': 'noop'}}]
call = {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': {'unit': 'c', 'city': 'Zürich', 'opts': {'z': 1, 'a': [1, 2]}}}}
CASES = [
    {'messages': [{'role': 'user', 'content': 'hi'}]},
    {'messages': [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'hi'}], 'reasoning_effort': 'low'},
    {'messages': [{'role': 'user', 'content': 'q'}], 'reasoning_effort': 0},
    {'messages': [{'role': 'user', 'content': 'q'}], 'reasoning_effort': 0.5},
    {'messages': [{'role': 'user', 'content': 'q'}], 'reasoning_effort': ' max '},
    {'messages': [{'role': 'system', 'content': 'only system'}]},
    {'messages': [{'role': 'user', 'content': '2+2?'}, {'role': 'assistant', 'content': '4', 'reasoning_content': 'easy'},
                  {'role': 'user', 'content': 'and 3+3?'}, {'role': 'assistant', 'content': '6'}, {'role': 'user', 'content': ''}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'part one'}, 'part two', {'text': 'untyped'}]}]},
    {'messages': [{'role': 'user', 'content': 'weather?'}, {'role': 'assistant', 'content': '', 'tool_calls': [call]},
                  {'role': 'tool', 'tool_call_id': 'call_1', 'content': '{"t":18}'}, {'role': 'tool', 'name': 'noop', 'content': 'ok'}],
     'tools': tools},
    {'messages': [{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'name': 'get_weather', 'content': None, 'reasoning_content': 'r',
                   'tool_calls': [call]}], 'tools': tools},
    {'messages': [{'role': 'user', 'content': 'ünïcödé ✓ 日本語'}, {'role': 'assistant', 'content': 'ok'}]},
]


def main():
    model, base = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8080')
    _, kv, _, _ = gguf_dump.parse(model)
    env = jinja2.Environment(extensions=[GenerationExt, 'jinja2.ext.loopcontrols'], trim_blocks=True, lstrip_blocks=True)
    env.filters['tojson'] = tojson
    env.globals['raise_exception'] = raise_exception
    tmpl = env.from_string(kv['tokenizer.chat_template'])
    bad = 0
    for i, case in enumerate(CASES):
        ref = tmpl.render(messages=case['messages'], tools=case.get('tools'), reasoning_effort=case.get('reasoning_effort'))
        server_case = json.loads(json.dumps(case))   # the server receives OpenAI-style string arguments
        for m in server_case['messages']:
            for c in m.get('tool_calls') or []:
                c['function']['arguments'] = json.dumps(c['function']['arguments'])
        req = urllib.request.Request(base + '/apply-template', data=json.dumps(server_case).encode(), headers={'Content-Type': 'application/json'})
        got = json.loads(urllib.request.urlopen(req).read())['prompt']
        ok = got == ref
        bad += not ok
        print(f'case {i}: {"ok" if ok else "MISMATCH"}')
        if not ok:
            print('  ref:', repr(ref))
            print('  got:', repr(got))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
