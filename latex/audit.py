import re

# Use proper escaping for LaTeX backslash in regex
with open('build/main.tex', 'r', encoding='utf-8') as f:
    content = f.read()

# Find unclosed braces
open_braces = content.count('{')
close_braces = content.count('}')
print(f'Braces: {open_braces} open, {close_braces} close')

# Find \bibitem patterns and check citation keys (double backslash in file -> need double for regex)
bibitems = re.findall(r'\\bibitem\{([^}]*)\}', content)
print(f'Total bibitems: {len(bibitems)}')

# Find \cite patterns
cites = re.findall(r'\\cite\{([^}]*)\}', content)
cited_keys = []
for grp in cites:
    for k in grp.split(','):
        k = k.strip()
        if k:
            cited_keys.append(k)

unique_cited = list(dict.fromkeys(cited_keys))
print(f'Total cite keys: {len(unique_cited)}')

# Check for undefined citations
undefined = [k for k in unique_cited if k not in bibitems]
if undefined:
    print(f'ERROR - Undefined citations ({len(undefined)}): {undefined[:10]}...')
else:
    print('All citations defined')

# Check for orphaned bibitems
orphaned = [k for k in bibitems if k not in unique_cited]
if orphaned:
    print(f'WARNING - Orphaned bibitems ({len(orphaned)}): {orphaned[:10]}...')
else:
    print('No orphaned bibitems')

# Check for duplicate bibitems
from collections import Counter
dup_bibs = [k for k, v in Counter(bibitems).items() if v > 1]
if dup_bibs:
    print(f'ERROR - Duplicate bibitems: {dup_bibs}')
else:
    print('No duplicate bibitems')