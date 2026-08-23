import importlib.util
import tkinter as tk

spec = importlib.util.spec_from_file_location("kk1mod", "kk1.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

root = tk.Tk()
root.withdraw()
app = module.MusicRecommenderApp(root)

for sid in [module.raw_data[i]["id"] for i in range(3)]:
    app.check_vars[sid].set(True)

app.run()
rows = app.tree.get_children()
print("tree_rows", len(rows))
if rows:
    print("first_row", app.tree.item(rows[0], "values"))

root.destroy()
