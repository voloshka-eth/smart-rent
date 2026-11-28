from collections import defaultdict

rows = [
    ('Kraków', 2500),
    ('Wrocław', 3000),
    ('Kraków', 3500),
    ('Kraków', 4000)
]

prior = 3000.0
strength = 1.0
history = defaultdict(list)

print('Lp | miasto   | prawdziwa cena | ordered TS | uzyte historyczne ceny')

for i, (city, price) in enumerate(rows, 1):
    seen = history[city]
    ts = (sum(seen) + strength * prior) / (len(seen) + strength)

    print(f'{i:2d} | {city:8s} | {price:14.0f} | {ts:10.0f} | {seen}')
    seen.append(price)

ordered_ts = (2500 + 3000) / 2
greedy_ts = (2500 + 3500 + 4000 + 3000) / 4

assert ordered_ts == 2750
assert greedy_ts == 3250

print('\nWiersz 3: ordered TS = 2750 PLN (bez jego 3500 PLN)')
print('Wiersz 3: greedy TS = 3250 PLN (wykorzystuje wlasna etykiete -> leakage)')