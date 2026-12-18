"""Tables and figures for the Quarto reports in reports/, read from runs/.

Three modules, used in this order:

- runs     : what a run folder holds, as numbers and data frames (no drawing)
- figures  : matplotlib figures from those numbers, in the scratch figures' colours
- sections : blocks of markdown that a report's `output: asis` chunks print

The reports themselves then hold mostly text, plus one-line chunks such as
`print_run_results("mlp_single")`.
"""
