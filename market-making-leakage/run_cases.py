"""Extra Nash cases: A strong/persistent signal, B weak/fast signal.
Progress-logged, per-round checkpoints via train_nash cache (config hash)."""
import json, os, time
from game import Game, optimum_quad, set_params
from train_nash import CONFIG, train, exploitability
HERE=os.path.dirname(os.path.abspath(__file__))
CASES={
 "A_strong_persistent": dict(params=dict(SIG_A=7.5, ETA_A=0.15), init_beta=[0.4,0.05,0.15,0.15], seed=1),
 "B_weak_fast": dict(params=dict(SIG_A=3.5, ETA_A=0.7), init_beta=[0.7,0.05,0.15,0.15], seed=2),
}
def main():
    logf=open(os.path.join(HERE,"cache","run_cases.log"),"a",buffering=1)
    def log(m): print(m,flush=True); logf.write(f"{time.strftime('%H:%M:%S')} {m}\n")
    out={}
    if os.path.exists(os.path.join(HERE,"cases_results.json")):
        out=json.load(open(os.path.join(HERE,"cases_results.json")))
    for name,over in CASES.items():
        if name in out and out[name].get("exploitability"):
            log(f"{name}: cached results, skip"); continue
        cfg={**CONFIG, **over, "version":2}
        set_params(**cfg["params"]); th=optimum_quad(cfg["params"])
        log(f"=== {name} params={cfg['params']} theory beta0={th['beta0']:.3f} ba={th['beta_alpha']:.3f} JM={th['JM']:.3f} JI={th['JI']:.3f} shadow={th['shadow']:.3f}")
        informed,mm,history=train(cfg,log=log)
        ex=exploitability(Game(),informed,mm,log=log,params=cfg["params"])
        out[name]=dict(config=cfg,theory=th,history=history,exploitability=ex,
                       final_beta=mm.beta_mean.tolist())
        json.dump(out,open(os.path.join(HERE,"cases_results.json"),"w"),indent=1)
        log(f"=== {name} DONE learned={ [round(x,3) for x in mm.beta_mean]} nash_gap={ex['nash_gap']:.3f}")
    set_params()
    log("all cases done")
if __name__=="__main__": main()
