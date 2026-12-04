import re

# Comprehensive LaTeX error check
with open('build/main.tex', 'r', encoding='utf-8') as f:
    content = f.read()

print('=== Paper 1 LaTeX Error Check ===')

# 1. Check for unclosed environments
environments = ['document', 'abstract', 'introduction', 'methods', 'results', 'discussion', 'conclusion', 'references', 'bibliography', 'table', 'figure', 'enumerate', 'itemize', 'description', 'quote', 'verse', 'theorem', 'lemma', 'corollary', 'proposition', 'definition', 'example', 'remark']

# Find begin/end pairs
begins = re.findall(r'\\begin\{([^}]*)\}', content)
ends = re.findall(r'\\end\{([^}]*)\}', content)

from collections import Counter
begin_count = Counter(begins)
end_count = Counter(ends)

print(f'Environment pairs: {len(begins)} begins, {len(ends)} ends')
if set(begin_count.keys()) != set(end_count.keys()):
    print(f'ERROR - Mismatched environments')
    for env in set(list(begin_count.keys()) + list(end_count.keys())):
        print(f'  {env}: begin={begin_count.get(env,0)}, end={end_count.get(env,0)}')
else:
    print('Environment pairs match')

# 2. Check for undefined labels
labels = re.findall(r'\\label\{([^}]*)\}', content)
reffs = re.findall(r'\\ref\{([^}]*)\}|\\pageref\{([^}]*)\}', content)
refs = [r for pair in reffs for r in pair if r]
print(f'Labels: {len(labels)}, Refs: {len(refs)}')

undefined_refs = [r for r in refs if r not in labels]
if undefined_refs:
    print(f'ERROR - Undefined refs: {undefined_refs[:5]}...')
else:
    print('All refs defined')

# 3. Check for special characters that need escaping
# (In LaTeX content, we're checking for things that might cause issues)
print('Braces check: open={}, close={} (difference={})'.format(
    content.count('{'), content.count('}'),
    content.count('{') - content.count('}')
))

# 4. Check for common LaTeX warnings
if '??' in content:
    print('WARNING - Found ?? (undefined reference)')
if '\\ref{' in content and '??' not in content:
    print('References look OK')

# 5. Check for missing \end{document}
if '\\end{document}' in content:
    print('\\end{document} present')
else:
    print('ERROR - Missing \\end{document}')

# 6. Check for \begin{document}
if '\\begin{document}' in content:
    print('\\begin{document} present')
else:
    print('ERROR - Missing \\begin{document}')