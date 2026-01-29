"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        # Special case: "load2" packs 2 load slots into one instruction
        instrs = []
        for engine, slot in slots:
            if engine == "load2":
                # slot is a tuple of 2 load operations
                instrs.append({"load": [slot[0], slot[1]]})
            else:
                instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_vhash(self, val_hash_addr, tmp1, tmp2, round, vec_group):
        """Vector version of hash - operates on VLEN elements at once."""
        slots = []

        return slots

    def build_kernel(self, forest_height: int, n_nodes: int, batch_size: int, rounds: int):
        """
        Vectorized implementation using VLEN=8 element vectors.
        The main challenge is that node_val lookup uses indirect indexing (gather),
        which must still be done with scalar loads.
        """
        # Scalar temps
        tmp0 = self.alloc_scratch("tmp1")
        # Scratch space addresses for header values
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp0, i))
            self.add("load", ("load", self.scratch[v], tmp0))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        hash_stages = []
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            val1_addr = self.scratch_const(val1)
            val3_addr = self.scratch_const(val3)
            vval1 = self.alloc_scratch(f"vval1_{hi}", VLEN)
            vval3 = self.alloc_scratch(f"vval3_{hi}", VLEN)
            # Broadcast constants to vector temps
            self.add("valu", ("vbroadcast", vval1, val1_addr))
            self.add("valu", ("vbroadcast", vval3, val3_addr))
            hash_stages.append((op1, vval1, op2, op3, vval3))

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting vectorized loop"))

        body = []

        # Scalar scratch registers
        tmp_iaddr = self.alloc_scratch("tmp_iaddr")
        tmp_vaddr = self.alloc_scratch("tmp_vaddr")
        # Vector scratch registers (each is VLEN contiguous words)
        v_idx = self.alloc_scratch("v_idx", VLEN)
        v_val = self.alloc_scratch("v_val", VLEN)
        v_node_val = self.alloc_scratch("v_node_val", VLEN)
        v_addr = self.alloc_scratch("v_addr", VLEN)  # for gather addresses
        v_tmp1 = self.alloc_scratch("v_tmp1", VLEN)
        v_tmp2 = self.alloc_scratch("v_tmp2", VLEN)

        # Pre-broadcast constants to vectors
        v_zero = self.alloc_scratch("v_zero", VLEN)
        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)
        v_n_nodes = self.alloc_scratch("v_n_nodes", VLEN)
        v_forest_p = self.alloc_scratch("v_forest_p", VLEN)
        body.append(("valu", ("vbroadcast", v_zero, zero_const)))
        body.append(("valu", ("vbroadcast", v_one, one_const)))
        body.append(("valu", ("vbroadcast", v_two, two_const)))
        body.append(("valu", ("vbroadcast", v_n_nodes, self.scratch["n_nodes"])))
        body.append(("valu", ("vbroadcast", v_forest_p, self.scratch["forest_values_p"])))

        n_vec_groups = batch_size // VLEN
        print("n_vec_groups=", n_vec_groups)

        for round in range(rounds):
            for vg in range(n_vec_groups):
                base_i = vg * VLEN
                base_i_const = self.scratch_const(base_i)

                # Load indices: idx[0:VLEN] = mem[inp_indices_p + base_i : inp_indices_p + base_i + VLEN]
                body.append(("alu", ("+", tmp_iaddr, self.scratch["inp_indices_p"], base_i_const)))
                body.append(("alu", ("+", tmp_vaddr, self.scratch["inp_values_p"], base_i_const)))

                body.append(("load", ("vload", v_idx, tmp_iaddr)))
                body.append(("load", ("vload", v_val, tmp_vaddr)))

                # Gather node_val using load_offset - compute all addresses first, then load 2 per cycle
                body.append(("valu", ("+", v_addr, v_forest_p, v_idx)))
                for vi in range(VLEN):
                    body.append(("load", ("load_offset", v_node_val, v_addr, vi)))

                # val = myhash(val ^ node_val) - vectorized

                body.append(("valu", ("^", v_val, v_val, v_node_val)))
                for hi, (op1, vval1, op2, op3, vval3) in enumerate(hash_stages):
                    body.append(("valu", (op1, v_tmp1, v_val, vval1)))
                    body.append(("valu", (op3, v_tmp2, v_val, vval3)))
                    body.append(("valu", (op2, v_val, v_tmp1, v_tmp2)))

                # idx = 2* idx + (1 + (val & 1))
                body.append(("valu", ("&", v_tmp1, v_val, v_one)))
                body.append(("valu", ("+", v_tmp2, v_tmp1, v_one)))
                body.append(("valu", ("multiply_add", v_idx, v_idx, v_two, v_tmp2)))

                # idx = 0 if idx >= n_nodes else idx
                body.append(("valu", ("<", v_tmp1, v_idx, v_n_nodes)))
                body.append(("valu", ("*", v_idx, v_idx, v_tmp1)))

                # Store indices back
                body.append(("store", ("vstore", tmp_iaddr, v_idx)))
                # Store values back
                body.append(("store", ("vstore", tmp_vaddr, v_val)))

        body_instrs = self.build(body)
        self.instrs.extend(body_instrs)
        self.instrs.append({"flow": [("pause",)]})


BASELINE = 147734


def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
