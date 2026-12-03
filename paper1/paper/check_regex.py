import re

with open('build/main.tex', 'r', encoding='utf-8') as f:
    content = f.read()

# Count the backslash occurrences
single_backslash = content.count('\\')
double_backslash = content.count('\\\\')

print(f'Single backslash count (escaped \\\\): {single_backslash}')
print(f'Double backslash count (escaped \\\\\\\\: {double_backslash}')

# Try finding with simple pattern
bibitems = re.findall(r'\\bibitem\{([^}]*)\}', content)
print(f'Total bibitems found: {len(bibitems)}')

# Try bytes pattern
bibitems2 = re.findall(rb'\\bibitem\{([^}]*)\}', content.encode('utf-8'))
print(f'Total bibitems found (bytes): {len(bibitems2)}')

# Print first few
if bibitems:
    print(f'First 5: {bibitems[:5]}')
if bibitems2:
    print(f'First 5 (bytes): {bibitems2[:5]}')