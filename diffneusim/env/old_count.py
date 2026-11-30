"""env14's count of the calls that still reach the OLD engine once env14 is installed (ENGINE_UNIFY_PLAN.md item 3.0.1; the review, 11-09).

Before this, count["old_sim"] was set to 0 and never incremented, so t4_collect.py's `old_sim == 0` checked nothing. E0_ENGINE14=1 replaces
only env.sim.step. These routes into the old engine remain, each counted here by a wrapper that makes the same call with the same arguments
and adds an integer:
  old_act      env._activation: the old sim's activate, bound at the env's construction (gpu_fullbody_vec_env.py:134), before env14 installs;
               rew14_hook replaces it with an identity under E0_REW14_SKIP_ENV_ACT=1, and then it is never called
  old_contact  contact_force through env14's Sim.__getattr__ (gpu_fullbody_vec_env.py:759, 882, 1333; rew14_hook's cfnorm) and the env
               module's gpu_bridge.contact_force_gpu (:1013, :1048)
  old_equil    the old mtu_gpu.equilibrate_fibers through env._myoleg_gpu (:699); with E0_ENV14_EQUIL14 the proxy replaces it with env14's
               own, which is not counted
  old_other    any other callable reached through Sim.__getattr__, env._myoleg_gpu or the env module's gpu_bridge (name kept in .names)
  old_sim      their sum: every call into the old engine after the install
Not counted, by design: the parser and the model dims (`_dnmodel_json`, `dims`, `muscle_l_opts`, `_load_lopt`: no engine work), attribute reads
(`sim.path`: kept in .reads), and the construction itself (the env is built and its first reset equilibrated on the old engine before env14
exists: count["old_construct"] = 1 records that, always).
Torch-free, so its test (test_old_count.py) runs anywhere."""
import collections

PARSE = frozenset({"_dnmodel_json", "dims", "muscle_l_opts", "_load_lopt"})
KEYS = ("old_act", "old_contact", "old_equil", "old_other", "old_sim")


class OldCount:
    def __init__(self, count):
        self.count = count
        for k in KEYS:
            count[k] = 0
        count["old_construct"] = 1
        self.names = collections.Counter()   # every counted call, by route and name
        self.reads = collections.Counter()   # non-callable attributes read through a forward

    def _hit(self, key, name):
        self.count[key] += 1
        self.count["old_sim"] += 1
        self.names[name] += 1

    def wrap(self, key, name, fn):
        def counted(*a, **kw):
            self._hit(key, name)
            return fn(*a, **kw)
        return counted

    def forward(self, route, obj, name):
        """getattr(obj, name) as a forward does it, with a callable wrapped so that a call counts"""
        v = getattr(obj, name)
        if not callable(v):
            self.reads[f"{route}.{name}"] += 1
            return v
        if name in PARSE:
            return v
        key = "old_contact" if name.startswith("contact_force") else "old_equil" if name == "equilibrate_fibers" else "old_other"
        return self.wrap(key, f"{route}.{name}", v)

    def proxy(self, route, obj):
        """a stand-in for a module or object whose every callable attribute counts (attributes set on the proxy itself are not counted)"""
        oc = self

        class Proxy:
            def __getattr__(self, name):
                return oc.forward(route, obj, name)
        return Proxy()


def install(env, e14):
    """wrap the env's routes into the old engine; called by Env14.__init__ after it keeps env.sim as old_sim. Returns the OldCount."""
    oc = OldCount(e14.count)
    env._activation = oc.wrap("old_act", "env._activation", env._activation)
    env._myoleg_gpu = oc.proxy("mtu_gpu", env._myoleg_gpu)
    import sys
    mod = sys.modules.get(type(env).__module__)
    if mod is not None and hasattr(mod, "_bridge"):
        # the env module's gpu_bridge handle (a module global): the original is kept once, so a second install re-points the proxy
        # to its own count instead of nesting proxies
        orig = getattr(mod, "_bridge_unproxied", None) or mod._bridge
        mod._bridge_unproxied = orig
        mod._bridge = oc.proxy("gpu_bridge", orig)
    return oc
