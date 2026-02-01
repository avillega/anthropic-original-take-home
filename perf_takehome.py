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
from dataclasses import dataclass, field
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


@dataclass
class VReg:
    id: int
    is_vec: bool = False
    producer: int | None = None  # idx of the instruction that produces this Reg
    last_use: int = 0
    addr: int | None = None


@dataclass
class SSAInst:
    idx: int  # position in instruction list
    engine: Engine
    op: str
    dest: VReg | None = None  # can be none for stored
    src: list[VReg | int] = field(default_factory=list)


class SSABuilder:
    def __init__(self):
        self.instructions: list[SSAInst] = list()
        self.next_reg = 0

    def _vreg(self, is_vec: bool) -> VReg:
        vreg = VReg(self.next_reg, is_vec=is_vec)
        self.next_reg += 1
        return vreg

    def _emit(self, engine, op, dest, srcs) -> VReg:
        idx = len(self.instructions)
        if dest:
            dest.producer = idx

        instr = SSAInst(idx, engine, op, dest, srcs)
        self.instructions.append(instr)
        for src in [src for src in instr.src if isinstance(src, VReg)]:
            src.last_use = instr.idx

        return dest

    def _is_ready(self, instr: SSAInst, done: list[bool]) -> bool:
        for src in instr.src:
            if isinstance(src, VReg):
                if src.producer is not None and not done[src.producer]:
                    return False

        return True

    def const(self, value: int) -> VReg:
        dst = self._vreg(is_vec=False)
        return self._emit("load", "const", dst, [value])

    def alu(self, op, src1: VReg, src2: VReg, dst_vec=False) -> VReg:
        dst = self._vreg(is_vec=dst_vec)
        return self._emit("alu", op, dst, [src1, src2])

    def valu(self, op, vsrc1: VReg, vsrc2: VReg) -> VReg:
        dst = self._vreg(is_vec=True)
        return self._emit("valu", op, dst, [vsrc1, vsrc2])

    def valu3(self, op, vsrc1: VReg, vsrc2: VReg, vsrc3: VReg) -> VReg:
        dst = self._vreg(is_vec=True)
        return self._emit("valu", op, dst, [vsrc1, vsrc2, vsrc3])

    def vbroadcast(self, scalar: VReg) -> VReg:
        dst = self._vreg(is_vec=True)
        assert not scalar.is_vec
        return self._emit("valu", "vbroadcast", dst, [scalar])

    def vload(self, addr: VReg) -> VReg:
        dst = self._vreg(is_vec=True)
        return self._emit("load", "vload", dst, [addr])

    def load(self, addr: VReg) -> VReg:
        dst = self._vreg(is_vec=False)
        return self._emit("load", "load", dst, [addr])

    def load_offset(self, dst, addr, offset):
        assert dst.is_vec
        assert addr.is_vec
        self._emit("load", "load_offset", dst, [addr, offset])

    def vstore(self, addr, vsrc) -> VReg:
        return self._emit("store", "vstore", None, [addr, vsrc])

    def store(self, addr, src) -> VReg:
        return self._emit("store", "store", None, [addr, src])

    def build_kernel(self, batch_size: int, rounds: int, vlen: int, unroll: int = 16):
        header_addrs = [self.const(i) for i in range(7)]
        [
            h_rounds,
            h_n_nodes,
            h_batch_size,
            h_forest_height,
            h_forest_values_p,
            h_inp_indices_p,
            h_inp_values_p,
        ] = [self.load(h_addr) for h_addr in header_addrs]

        vone = self.vbroadcast(self.const(1))
        vtwo = self.vbroadcast(self.const(2))
        v_n_nodes = self.vbroadcast(h_n_nodes)
        v_forest_p = self.vbroadcast(h_forest_values_p)

        hash_stages = []
        for _, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            vval1 = self.vbroadcast(self.const(val1))
            vval3 = self.vbroadcast(self.const(val3))
            hash_stages.append((op1, vval1, op2, op3, vval3))

        vec_groups = batch_size // vlen

        for vg_base in range(0, vec_groups, unroll):
            # Load all unrolled groups
            vg_data = []
            for u in range(unroll):
                vg = vg_base + u
                if vg >= vec_groups:
                    break
                i = self.const(vg * vlen)
                iaddr = self.alu("+", h_inp_indices_p, i)
                vaddr = self.alu("+", h_inp_values_p, i)
                vidx = self.vload(iaddr)
                vval = self.vload(vaddr)
                vg_data.append((iaddr, vaddr, vidx, vval))

            for _ in range(rounds):
                # Compute tree addresses for ALL groups first
                vtree_addrs = []
                for iaddr, vaddr, vidx, vval in vg_data:
                    vtree_addr = self.valu("+", v_forest_p, vidx)
                    vtree_addrs.append(vtree_addr)

                # Gather for ALL groups (scheduler interleaves these)
                vnode_vals = []
                for vtree_addr in vtree_addrs:
                    vnode_val = self._vreg(is_vec=True)
                    for vi in range(vlen):
                        self.load_offset(vnode_val, vtree_addr, vi)
                    vnode_vals.append(vnode_val)

                # Hash for ALL groups (can overlap with later gathers)
                new_vg_data = []
                for idx, (iaddr, vaddr, vidx, vval) in enumerate(vg_data):
                    vval = self.valu("^", vval, vnode_vals[idx])
                    for op1, vval1, op2, op3, vval3 in hash_stages:
                        vt1 = self.valu(op1, vval, vval1)
                        vt2 = self.valu(op3, vval, vval3)
                        vval = self.valu(op2, vt1, vt2)

                    # idx = 2* idx + (1 + (val & 1))
                    vand = self.valu("&", vval, vone)
                    vplus = self.valu("+", vand, vone)
                    vidx = self.valu3("multiply_add", vidx, vtwo, vplus)

                    # idx = 0 if idx >= n_nodes else idx
                    vless = self.valu("<", vidx, v_n_nodes)
                    vidx = self.valu("*", vidx, vless)
                    new_vg_data.append((iaddr, vaddr, vidx, vval))

                vg_data = new_vg_data
            ###=========end for rounds

            # Store all groups
            for iaddr, vaddr, vidx, vval in vg_data:
                self.vstore(iaddr, vidx)
                self.vstore(vaddr, vval)

    def build(self, batch_size: int, rounds: int, vlen: int):
        self.build_kernel(batch_size=batch_size, rounds=rounds, vlen=vlen)
        cycles = self.schedule()
        self.register_allocation(cycles)
        machine_instr = self.codegen(cycles)
        return machine_instr

    def schedule(self):
        done = [False] * len(self.instructions)
        cycles = list()

        while not all(done):
            cycle: list[SSAInst] = list()
            capacity = {**SLOT_LIMITS}
            to_mark = []
            for inst in self.instructions:
                if not done[inst.idx] and self._is_ready(inst, done) and capacity[inst.engine] > 0:
                    cycle.append(inst)
                    capacity[inst.engine] -= 1
                    to_mark.append(inst.idx)
            for idx in to_mark:
                done[idx] = True
            cycles.append(cycle)

        self.print_utilization(cycles)
        return cycles

    def print_utilization(self, cycles: list[list[SSAInst]]):
        from collections import defaultdict

        engine_usage: dict[str, list[int]] = defaultdict(list)
        total_slots_used = 0
        total_slots_available = 0

        for cycle in cycles:
            cycle_usage: dict[str, int] = defaultdict(int)
            for instr in cycle:
                cycle_usage[instr.engine] += 1

            for engine, limit in SLOT_LIMITS.items():
                if engine == "debug":
                    continue
                used = cycle_usage.get(engine, 0)
                engine_usage[engine].append(used)
                total_slots_used += used
                total_slots_available += limit

        print(f"\n{'=' * 60}")
        print(f"SCHEDULER UTILIZATION STATS ({len(cycles)} cycles)")
        print(f"{'=' * 60}")

        for engine in ["alu", "valu", "load", "store", "flow"]:
            usage = engine_usage[engine]
            limit = SLOT_LIMITS[engine]
            total_used = sum(usage)
            max_possible = limit * len(cycles)
            avg = total_used / len(cycles) if cycles else 0
            peak = max(usage) if usage else 0
            utilization = (total_used / max_possible * 100) if max_possible > 0 else 0

            print(
                f"{engine:6}: avg={avg:5.2f}/{limit}  peak={peak:2}/{limit}  util={utilization:5.1f}%  total={total_used}"
            )

        overall_util = (total_slots_used / total_slots_available * 100) if total_slots_available > 0 else 0
        print(f"{'=' * 60}")
        print(f"Overall: {total_slots_used}/{total_slots_available} slots ({overall_util:.1f}%)")
        print(f"{'=' * 60}\n")

    def register_allocation(self, cycles: list[list[SSAInst]]):  # map v_reg -> addr
        free_scalars: list[int] = []
        free_vectors: list[int] = []
        ptr = 0

        def alloc_vec(dst: VReg):
            assert dst.is_vec
            nonlocal ptr
            nonlocal free_vectors
            addr: int
            if free_vectors:
                addr = free_vectors.pop()
            else:
                addr = ptr
                ptr += VLEN

            assert ptr < SCRATCH_SIZE
            dst.addr = addr

        def alloc_scalar(dst: VReg):
            assert not dst.is_vec
            nonlocal ptr
            nonlocal free_scalars
            addr: int
            if free_scalars:
                addr = free_scalars.pop()
            else:
                addr = ptr
                ptr += 1

            assert ptr < SCRATCH_SIZE
            dst.addr = addr

        for cycle in cycles:
            # Allocate dst
            for instr in cycle:
                if (dst := instr.dest) is not None:
                    if dst.addr is None:
                        if dst.is_vec:
                            alloc_vec(dst)
                        else:
                            alloc_scalar(dst)

            # Free resources
            for instr in cycle:
                for src in instr.src:
                    if isinstance(src, VReg) and src.last_use == instr.idx:
                        addr = src.addr
                        assert addr is not None
                        if src.is_vec:
                            free_vectors.append(addr)
                        else:
                            free_scalars.append(addr)

    def codegen(self, cycles: list[list[SSAInst]]):
        code_cycles: list[dict[Engine, list[tuple]]] = []
        for cycle in cycles:
            code_cycle: dict[Engine, list[tuple]] = {}
            for instr in cycle:
                if instr.engine not in code_cycle:
                    code_cycle[instr.engine] = []

                code_cycle[instr.engine].append(self.emit_gen(instr.engine, instr))

            code_cycles.append(code_cycle)

        return code_cycles

    def emit_gen(self, engine: Engine, instr: SSAInst) -> tuple:
        match engine:
            case "alu":
                assert instr.dest is not None
                assert isinstance(instr.src[0], VReg)
                assert isinstance(instr.src[1], VReg)
                return (instr.op, instr.dest.addr, instr.src[0].addr, instr.src[1].addr)
            case "valu":
                assert instr.dest is not None
                match instr.op:
                    case "vbroadcast":
                        assert isinstance(instr.src[0], VReg)
                        return (instr.op, instr.dest.addr, instr.src[0].addr)
                    case "multiply_add":
                        assert isinstance(instr.src[0], VReg)
                        assert isinstance(instr.src[1], VReg)
                        assert isinstance(instr.src[2], VReg)
                        return (
                            instr.op,
                            instr.dest.addr,
                            instr.src[0].addr,
                            instr.src[1].addr,
                            instr.src[2].addr,
                        )
                    case _:
                        assert isinstance(instr.src[0], VReg)
                        assert isinstance(instr.src[1], VReg)
                        return (instr.op, instr.dest.addr, instr.src[0].addr, instr.src[1].addr)

            case "load":
                match instr.op:
                    case "load":
                        dest, src = instr.dest, instr.src[0]
                        assert dest is not None
                        assert isinstance(src, VReg)
                        return (instr.op, dest.addr, src.addr)
                    case "vload":
                        dest, src = instr.dest, instr.src[0]
                        assert dest is not None
                        assert isinstance(src, VReg)
                        assert dest.is_vec
                        assert not src.is_vec
                        return (instr.op, dest.addr, src.addr)
                    case "load_offset":
                        dest, src, offset = instr.dest, instr.src[0], instr.src[1]
                        assert dest is not None
                        assert isinstance(src, VReg)
                        assert isinstance(offset, int)
                        return ("load_offset", dest.addr, src.addr, offset)
                    case "const":
                        dest, value = instr.dest, instr.src[0]
                        assert dest is not None
                        assert isinstance(value, int)
                        return ("const", dest.addr, value)
                    case _:
                        raise NotImplementedError(f"Unknown load op {instr.op}")
            case "store":
                match instr.op:
                    case "store" | "vstore":
                        dest, addr, src = instr.dest, instr.src[0], instr.src[1]
                        assert dest is None
                        assert isinstance(addr, VReg)
                        assert isinstance(src, VReg)
                        return (instr.op, addr.addr, src.addr)
                    case _:
                        raise NotImplementedError(f"Unknown store op {instr.op}")
            case "flow":
                match instr.op:
                    case "pause":
                        return ("pause",)
                    case _:
                        raise NotImplementedError(f"Unknown flow op {instr.op}")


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

    def build_kernel(self, forest_height: int, n_nodes: int, batch_size: int, rounds: int):
        self.add("flow", ("pause",))
        ssa = SSABuilder()
        insts = ssa.build(batch_size, rounds, VLEN)
        self.instrs.extend(insts)
        self.add("flow", ("pause",))
        # print("instructions:", *self.instrs, sep="\n")

    def build_kernel_old(self, forest_height: int, n_nodes: int, batch_size: int, rounds: int):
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
        ), (
            f"Incorrect result on round {i}:\n machine: {machine.mem[inp_values_p : inp_values_p + len(inp.values)]}\nref: {ref_mem[inp_values_p : inp_values_p + len(inp.values)]}"
        )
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
