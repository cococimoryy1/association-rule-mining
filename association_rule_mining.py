import pandas as pd
from apyori import apriori


df = pd.read_excel('online retail.xlsx', sheet_name='Transc Aus')

print("=== INFO DATA ===")
print(df.head())
print("\nInfo data:")
print(df.info())

print("\nUkuran data:")
print(f"Jumlah baris: {df.shape[0]}")
print(f"Jumlah kolom: {df.shape[1]}")


df = df.dropna(subset=['Invoice', 'Description'])
df['Invoice'] = df['Invoice'].astype(str)
df['Description'] = df['Description'].str.strip()

item_counts = df['Description'].value_counts()
valid_items = item_counts[item_counts >= 3].index
df = df[df['Description'].isin(valid_items)]

grouped = df.groupby('Invoice')['Description'].apply(list)

transactions = grouped.values.tolist()
transactions = [list(set(t)) for t in transactions]

transactions = [t for t in transactions if len(t) >= 2]

print(f"\nSetelah preprocessing:")
print(f"Total transactions: {len(transactions)}")
print(f"Unique items: {len(set(item for t in transactions for item in t))}")
print(f"Rata-rata item per transaksi: {sum(len(t) for t in transactions)/len(transactions):.2f}")

print("\nContoh grouping (5 transaksi pertama):")
for i, (inv, items) in enumerate(zip(grouped.index[:5], transactions[:5])):
    print(f"Invoice {inv}: {items}")

min_support = 0.2  

print(f"\nMencari frequent itemsets dengan min_support = {min_support}")

min_confidence = 0.5  

rules = apriori(
    transactions,
    min_support=0.2,
    min_confidence=min_confidence,
    min_lift=1.0,
    min_length=2,
    max_length=3
)

results = list(rules)

print(f"\nJumlah itemset ditemukan: {len(results)}")

print("\n=== HASIL ASSOCIATION RULE ===\n")

if len(results) == 0:
    print("Tidak ada rule. Coba turunkan min_support ke 0.02 atau min_confidence ke 0.3")
else:
    rule_count = 0
    for i, item in enumerate(results):
        items = list(item.items)
        has_rule = any(
            list(stat.items_base) and list(stat.items_add)
            for stat in item.ordered_statistics
        )
        if not has_rule:
            continue

        print(f"Rule #{rule_count + 1}")
        print(f"Itemset  : {items}")
        print(f"Support  : {item.support:.4f} ({item.support*100:.1f}%)")

        for stat in item.ordered_statistics:
            base = list(stat.items_base)
            add  = list(stat.items_add)
            if base and add:
                rule_count += 1
                print(f"  Rule   : {base} => {add}")
                print(f"  Confidence : {stat.confidence:.4f} ({stat.confidence*100:.1f}%)")
                print(f"  Lift       : {stat.lift:.4f}")
        print("-" * 50)

    print(f"\nTotal rule dengan antecedent & consequent: {rule_count}")

print("\n=== EVALUASI CONFIDENCE TIAP RULE ===")
if len(results) > 0:
    for i, item in enumerate(results):
        for stat in item.ordered_statistics:
            base = list(stat.items_base)
            add  = list(stat.items_add)
            if base and add:
                interp = "KUAT" if stat.confidence >= 0.7 else "SEDANG" if stat.confidence >= 0.5 else "LEMAH"
                print(f"{base} => {add}")
                print(f"  Confidence = {stat.confidence:.4f} [{interp}]")
                print(f"  Lift = {stat.lift:.4f} ({'positif' if stat.lift > 1 else 'negatif'})")
                print()
else:
    print("Tidak ada rule untuk dievaluasi.")