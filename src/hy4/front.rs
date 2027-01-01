// One launch for all that a layer does for one token besides its routed experts: see kernels/hy4crew.h, whose structures these are.
// It is for passes of a single token with matrices in Q8_0; `eval_batch` does everything else step by step.

const CREW_RING: usize = 64;
const ROW_F32: i32 = 1;
const ROW_GLU: i32 = 2;
const ROW_INDEX: i32 = 4;
const ROW_COUNT: i32 = 8;
const CREW_WORDS: usize = 128;
/// So many experts at most come over PCIe while a layer's matrices are read.
const HAULS: usize = 8;
/// Bytes for what the waves give for the parts of the experts' tiles: of 32 rows, for two matrices and 12 parts of the columns.
const EXPERT_SUMS: usize = KX * XM / 32 * 2 * 12 * 32 * 4;
#[repr(C)] #[derive(Clone, Copy, Default)] struct RowJob { w: Ptr, s: Ptr, w2: Ptr, s2: Ptr, x: Ptr, y: Ptr, add: Ptr, scale: f32, k: i32, rows: i32, kind: i32, each: i32, segs: i32, portions: i32, cols: i32 }
impl RowJob {
    /// How the matrix is dealt out: `each` rows at a time, and of these one of `segs` parts of the columns. Small portions, so that all waves
    /// finish together. Who reads a result that comes in parts adds them up (`whole` and `streams` in hy4crew.h).
    fn portioned(mut self, parts: i32) -> RowJob {
        if self.rows == 0 { return self; }
        let one = self.kind & (ROW_F32 | ROW_GLU) != 0;
        self.segs = parts;
        self.each = if one { 1 } else if parts == 1 && self.k * 4 <= 4096 && self.rows % 4 == 0 { 4 } else { 2 };
        (self.portions, self.cols) = (self.rows / self.each * self.segs, self.k / self.segs);
        self
    }
}
#[repr(C)] #[derive(Clone, Copy, Default)] struct HcHalf { func: Ptr, scale: Ptr, base: Ptr, norm: Ptr }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct FrontLayer {
    up: RowJob, first: [RowJob; 6], second: [RowJob; 4], output: RowJob, third: [RowJob; 3], down: RowJob,
    attn: HcHalf, ffn: HcHalf,
    before_norm: Ptr, post_norm: Ptr, q_norm: Ptr, kv_norm: Ptr, k_norm: Ptr, ape: Ptr, pool_norm: Ptr, sinks: Ptr, expert_bias: Ptr,
    kw: Ptr, ks: Ptr, vw: Ptr, vs: Ptr, turns: Ptr,
    st: Ptr, xn: Ptr, xl: Ptr, mix1: Ptr, mix2: Ptr, lat_out: Ptr, routed: Ptr, expert_out: Ptr, qr_raw: Ptr, qr: Ptr, qraw: Ptr, qcur: Ptr, kvraw: Ptr, lat: Ptr, gate: Ptr, attn_out: Ptr,
    ik_raw: Ptr, ik: Ptr, iq: Ptr, iw: Ptr, scores: Ptr, logits: Ptr, latf: Ptr, now: Ptr,
    route: Ptr, cells: Ptr, pools: Ptr, mask: Ptr, pool_pos: Ptr, table: Ptr, was: Ptr, next: Ptr, bias: Ptr,
    now_parts: Ptr, logits_parts: Ptr, lat_parts: Ptr,
    mid: Ptr, sums: Ptr, tiles: Ptr,
    heads: i32, sparse: i32, kind: i32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct FrontArgs {
    f: Ptr, meet: Ptr, clock: Ptr, kv: Ptr, idx: Ptr, pool: Ptr, cpu: Ptr, flag: Ptr, mail: Ptr, hint: Ptr,
    turn: u32, todo: u32, seq: u32, before: u32,
    pos: i32, start: i32, p: [i32; 3], mrope: i32, new_pool: i32,
    tail: [u32; 4], cpu_us: f32, gpu_us: f32, begin_us: f32,
    size: u32, hauls: u32, sure: u32,
    arena: Ptr, ram: Ptr, hauled: Ptr,
    marks: Ptr,
}
const _: () = assert!(std::mem::size_of::<RowJob>() == 88 && std::mem::size_of::<FrontLayer>() == 1912 && std::mem::size_of::<FrontArgs>() == 200 && VT >= 7); // as in hy4crew.h
/// What a launch does: the end of the layer before; this layer's attention and the input of its second half; its routing and shared expert;
/// the experts that are on the card, in the formats of any.h.
const END: u32 = 1;
const ATTENTION: u32 = 2;
const ROUTING: u32 = 4;
const EXPERTS_TOO: u32 = 8;
/// What the launches of one pass have in common.
#[derive(Clone, Copy)] struct Front { pos: usize, start: i32, place: [i32; 3], tail: [u32; 4], mrope: i32 }
/// How many workgroups to launch (None: not tried yet, 0: the model's matrices are not for this), and the buffers that the layers' table is for.
#[derive(Default)] struct Crew { groups: Cell<Option<u32>>, turn: Cell<u32>, made: RefCell<Option<Scratch>> }

fn ab() -> bool { static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ON.get_or_init(|| std::env::var_os("PYROCLAST_AB").is_some()) }
fn other(s: &'static str) -> &'static str {
    static NAMES: Mutex<Vec<(&'static str, &'static str)>> = Mutex::new(vec![]);
    let mut l = NAMES.lock().unwrap();
    if let Some(x) = l.iter().find(|x| x.0 == s) { return x.1; }
    let n: &'static str = Box::leak(format!("B {s}").into_boxed_str());
    l.push((s, n));
    n
}
impl Engine {
    /// Whether a pass of one token may go this way. Brings the table of the layers up to date.
    fn front_ready(&self) -> bool {
        let crew = &self.near.crew;
        if crew.groups.get() == Some(0) { return false; }
        if crew.groups.get().is_none() {
            let plain = self.m.blocks.iter().enumerate().all(|(b, x)| {
                let (a, i) = (&x.attn, x.attn.indexer.as_ref());
                let mats = [&a.q_a, &a.q_b, &a.kv_a_mqa, &a.gate, &a.output].iter().all(|m| m.fmt == 0) && a.k_b.fmt == 0 && a.v_b.fmt == 0 && i.is_none_or(|i| i.attn_k.fmt == 0 && i.attn_q_b.fmt == 0);
                let Ffn::Moe(q) = &x.ffn else { return mats && b == 0 };
                mats && b > 0 && [&q.routed_down, &q.routed_up, &q.shared_gate, &q.shared_up, &q.shared_down].iter().all(|m| m.fmt == 0)
            });
            if !plain || std::env::var_os("PYROCLAST_FRONT").is_some_and(|v| v == "0") { crew.groups.set(Some(0)); return false; }
        }
        if crew.made.borrow().as_ref() != Some(&self.sc) {
            let all: Vec<FrontLayer> = (0..=BLOCKS).map(|b| self.front_layer(b)).collect();
            self.main.copy_h2d(self.sc.front, all.as_ptr() as _, std::mem::size_of_val(&all[..]));
            self.main.sync();
            *crew.made.borrow_mut() = Some(self.sc);
        }
        if crew.groups.get().is_none() {
            // One workgroup on each pair of compute units. Some drivers count pairs, others single units: how many are there at the same time?
            let units = hip::gpu().units;
            crew.groups.set(Some(units));
            self.main.zero(self.sc.meet, CREW_RING * CREW_WORDS * 4);
            let most = (0..3).map(|_| {
                let at = self.sc.meet + ((crew.turn.get() as usize * CREW_WORDS + 5) * 4) as Ptr;
                self.front(0, 0, &Front { pos: 0, start: 0, place: [0; 3], tail: [0; 4], mrope: 0 }, -1);
                let mut n = 0u32;
                self.main.copy_d2h(&mut n as *mut u32 as _, at, 4);
                self.main.sync();
                n
            }).max().unwrap();
            self.main.zero(self.sc.meet, CREW_RING * CREW_WORDS * 4);
            crew.groups.set(Some(if (1..=units / 2).contains(&most) { units / 2 } else { units })); // too many do no harm, they come late
            if std::env::var_os("PYROCLAST_STAMPS").is_some() { println!("  {most} workgroups at once, {units} units"); }
        }
        true
    }
    /// What layer `b` needs; layer BLOCKS is the end of the last one.
    fn front_layer(&self, b: usize) -> FrontLayer {
        let mut f = self.front_jobs(b);
        let long = f.output.k / 4096;
        for (j, parts) in [(&mut f.up, 2), (&mut f.output, long.max(1)), (&mut f.down, 1)] { *j = j.portioned(parts); }
        for (j, parts) in f.first.iter_mut().zip([3, 3, 1, 1, 3, 1]).chain(f.second.iter_mut().zip([1; 4])).chain(f.third.iter_mut().zip([3, 3, 1])) { *j = j.portioned(parts); }
        f
    }
    fn front_jobs(&self, b: usize) -> FrontLayer {
        let (m, sc) = (&self.m, &self.sc);
        let moe = |b: usize| match m.blocks.get(b).map(|x| &x.ffn) { Some(Ffn::Moe(q)) => Some(q), _ => None };
        let job = |w: &model::Mat, x: Ptr, y: Ptr, k: usize, rows: usize| RowJob { w: w.w, s: w.s, x, y, scale: 1.0, k: k as i32, rows: rows as i32, ..RowJob::default() };
        let mut f = FrontLayer {
            turns: sc.turns_swa, st: sc.st, xn: sc.xn, xl: sc.cur_h, mix1: sc.mix1, mix2: sc.mix2, lat_out: sc.lat_out, routed: sc.routed_full, expert_out: sc.expert_out,
            qr_raw: sc.qr_raw, qr: sc.qr, qraw: sc.qraw, qcur: sc.qcur, kvraw: sc.kvraw, lat: sc.attn_lat, gate: sc.gate_logits, attn_out: sc.attn_out,
            ik_raw: sc.idx_ik_raw, ik: sc.idx_ik, iq: sc.idx_q, iw: sc.idx_w, scores: sc.scores, logits: sc.route_logits, latf: sc.latf,
            // these buffers have room for the tokens of a longer pass: behind the first one's place lie the parts
            logits_parts: sc.route_logits + (EXPERTS * 4) as Ptr, now_parts: sc.route_logits + (4 * EXPERTS * 4) as Ptr, lat_parts: sc.latf + (LATENT * 4) as Ptr,
            route: sc.route, mid: sc.expert_mid, sums: sc.expert_sums, tiles: sc.expert_sums + EXPERT_SUMS as Ptr, pools: sc.pool_cells, mask: sc.pool_mask, pool_pos: sc.pool_pos, ..FrontLayer::default()
        };
        if let Some(q) = b.checked_sub(1).and_then(moe) {
            f.up = RowJob { add: sc.shared_out, ..job(&q.routed_up, sc.lat_out, sc.routed_full, LATENT, H) };
            f.before_norm = m.blocks[b - 1].post_ffw_norm;
        }
        let Some(x) = m.blocks.get(b) else { return f };
        let (a, sparse, heads) = (&x.attn, model::is_sparse(b), model::head_count(b));
        let wide = heads * VAL_MLA;
        f.first[5] = job(&a.gate, sc.xn, sc.gate_logits, H, wide);
        f.first[0] = job(&a.q_a, sc.xn, sc.qr_raw, H, QR);
        f.first[1] = job(&a.kv_a_mqa, sc.xn, sc.kvraw, H, KEY_LEN);
        f.second[0] = job(&a.q_b, sc.qr, sc.qraw, QR, heads * KEY_MLA);
        f.output = job(&a.output, sc.attn_lat, sc.attn_out, wide, H);
        let half = |h: &model::Half, norm: Ptr| HcHalf { func: h.func, scale: h.scale, base: h.base, norm };
        (f.attn, f.ffn) = (half(&x.hc_attn, a.norm), half(&x.hc_ffn, x.ffn_norm));
        (f.post_norm, f.q_norm, f.kv_norm, f.sinks) = (a.post_norm, a.q_a_norm, a.kv_a_norm, a.sinks);
        (f.kw, f.ks, f.vw, f.vs) = (a.k_b.w, a.k_b.s, a.v_b.w, a.v_b.s);
        (f.heads, f.sparse) = (heads as i32, sparse as i32);
        if let (true, Some(ix)) = (sparse, a.indexer.as_ref()) {
            f.turns = sc.turns_sparse;
            f.first[2] = job(&ix.attn_k, sc.xn, sc.idx_ik_raw, H, INDEXER_KEY);
            f.first[3] = RowJob { w: ix.proj, x: sc.xn, y: sc.idx_w, scale: 1.0 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt(), k: H as i32, rows: INDEXER_HEADS as i32, kind: ROW_F32, ..RowJob::default() };
            f.second[1] = job(&ix.attn_q_b, sc.qr, sc.idx_q, QR, INDEXER_HEADS * INDEXER_KEY);
            for (i, (q, plain)) in [(&ix.comp_value, ix.comp_value_f32), (&ix.comp_gate, ix.comp_gate_f32)].into_iter().enumerate() {
                let y = (i * INDEXER_KEY) as Ptr; // within the token's row, see ROW_INDEX
                f.second[2 + i] = RowJob { kind: ROW_INDEX | if plain != 0 { ROW_F32 } else { 0 }, w: if plain != 0 { plain } else { q.w }, ..job(q, sc.idx_ik, y, INDEXER_KEY, INDEXER_KEY) };
            }
            (f.k_norm, f.ape, f.pool_norm) = (ix.k_norm, ix.comp_ape, ix.comp_norm);
            f.cells = sc.snap + (sparse_index(b).unwrap() * VT * TOP_K * 4) as Ptr;
        }
        if let Some(q) = moe(b) {
            let mi = b - 1;
            f.third[2] = RowJob { w2: q.shared_up.w, s2: q.shared_up.s, kind: ROW_GLU, ..job(&q.shared_gate, sc.xn, sc.shared_mid, H, M) };
            f.third[1] = RowJob { kind: ROW_COUNT, ..job(&q.routed_down, sc.xn, f.lat_parts, H, LATENT) };
            f.third[0] = RowJob { w: q.router, x: sc.xn, y: f.logits_parts, scale: 1.0, k: H as i32, rows: EXPERTS as i32, kind: ROW_F32 | ROW_COUNT, ..RowJob::default() };
            f.down = job(&q.shared_down, sc.shared_mid, sc.shared_out, M, H);
            f.kind = model::Model::kernel_kind(m.kinds[mi]);
            (f.expert_bias, f.table) = (q.bias, self.table + (mi * EXPERTS * 4) as Ptr);
            if mi > 0 {
                // the look at this layer's experts, and what the one at the layer before was off by
                let ((bias, was), (next, now)) = (self.foreseen(mi - 1), self.foreseen(mi));
                (f.bias, f.was, f.next, f.now) = (bias, if mi > 1 { was } else { 0 }, next, now);
                f.first[4] = RowJob { x: sc.cur_h, y: f.now_parts, ..f.third[0] };
            }
        }
        f
    }
    /// Queues the launch for layer `b`. `new_pool`: the indexer's pool that the token before has made complete, or -1.
    fn front(&self, b: usize, todo: u32, t: &Front, new_pool: i32) {
        let (sc, crew) = (&self.sc, &self.near.crew);
        let turn = crew.turn.get();
        crew.turn.set((turn + 1) % CREW_RING as u32);
        let (sparse, i) = (b < BLOCKS && model::is_sparse(b), sparse_index(b).unwrap_or(0));
        let share = self.share.unwrap_or(Share { begin: 1e9, ..Share::default() });
        let mail = |mi: usize| self.mails as Ptr + (mi * VT * MAIL) as Ptr;
        let mut a = FrontArgs {
            f: sc.front + (b * std::mem::size_of::<FrontLayer>()) as Ptr, meet: sc.meet, turn, todo,
            kv: self.kv_base(b.min(BLOCKS - 1)), idx: self.idx_base(i), pool: self.pool_base(i),
            pos: t.pos as i32, start: t.start, p: t.place, mrope: t.mrope, new_pool, tail: t.tail,
            cpu_us: share.cpu, gpu_us: share.gpu, begin_us: share.begin, arena: self.arena, ram: share.ram, ..FrontArgs::default()
        };
        if b >= 2 {
            let mi = b - 2;
            (a.cpu, a.flag, a.before) = (self.replies as Ptr + (mi * VT * XO * 4) as Ptr, self.reply_flags as Ptr + (mi * 64) as Ptr, seq_of(self.step, mi));
            if b < BLOCKS && todo & ATTENTION != 0 { a.hint = mail(mi) + HINT as Ptr; }
        }
        if let (Some(_), true) = (self.share, b > 2 && todo & (ATTENTION | ROUTING) == ATTENTION | ROUTING) {
            static WANT: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
            (a.hauls, a.sure) = *WANT.get_or_init(|| { let v: Vec<u32> = std::env::var("PYROCLAST_HAUL").unwrap_or("0,0".into()).split(',').map(|x| x.parse().unwrap()).collect(); (v[0].min(HAULS as u32), v[1]) });
            if ab() && self.step % 2 == 0 && std::env::var("PYROCLAST_AB").is_ok_and(|v| v == "haul") { a.hauls = 0; }
            (a.hauled, a.size) = (sc.haul, self.place((b - 1) * EXPERTS) as u32);
        }
        if todo & ROUTING != 0 { (a.mail, a.seq) = (mail(b - 1), seq_of(self.step, b - 1)); }
        if let (Some(h), true) = (stamps(), todo != 0) {
            // the kernel writes the clock at every meeting: as if each step between two were a launch
            let mut l = STAMPED.lock().unwrap();
            let first = l.len();
            a.clock = p((h + l.len() * 8) as *mut u8);
            if b < BLOCKS { a.marks = p((h + (1 << 20) - 8192 + b * 128) as *mut u8); }
            l.push("the threads arrive");
            if todo & END != 0 { l.extend(["waiting for the CPU's experts", "ffn end"]); }
            if todo & ATTENTION != 0 {
                l.extend(["streams", "q_a, kv_a", "norms, key", "q_b, indexer's row", "k_b, turns"]);
                if sparse { l.extend(["indexer: scores", "indexer: choice"]); }
                l.extend([if sparse { "attention: sparse layers" } else { "attention: window layers" }, "the rest of the gate", "gated", "output"]);
            }
            if todo & ROUTING != 0 { l.extend(["streams", "router, routed down", "shared expert, experts: gate, up"]); }
            if ab() && self.step % 2 == 1 { for x in &mut l[first..] { *x = other(x); } }
        }
        let odd = ab() && self.step % 2 == 1;
        static DEV_CO: std::sync::OnceLock<Option<(Module, Kernel, Kernel)>> = std::sync::OnceLock::new();
        let dev = DEV_CO.get_or_init(|| std::env::var("CREW_CO").ok().map(|p| { let m = Module::load(&std::fs::read(p).unwrap()).unwrap(); let (a, b) = (m.get("d_front"), m.get("d_front_b")); (m, a, b) }));
        let (ka, kb) = dev.as_ref().map_or((self.k.d_front, self.k.d_front_b), |d| (d.1, d.2));
        self.main.launch(if odd { kb } else { ka }, (crew.groups.get().unwrap_or(1), 1), 1024, &a);
        if let (Some(h), true) = (stamps(), b == 0) {
            // one word's round trips to the processor: from the letter to the answer, and how long the card had nothing else to do
            static SUM: Mutex<(f64, f64, f64, u64)> = Mutex::new((0.0, 0.0, 0.0, 0));
            let v = unsafe { std::slice::from_raw_parts_mut((h + (1 << 20) - 8192) as *mut u64, BLOCKS * 16) };
            let mut s = SUM.lock().unwrap();
            for b in 1..BLOCKS - 1 { let (mail, begin, end) = (v[b * 16 + 15], v[b * 16 + 29], v[b * 16 + 30]); if mail != 0 && end > mail && begin > mail { s.0 += (end - mail) as f64 / 100.0; s.1 += (begin - mail) as f64 / 100.0; s.2 += (end - begin) as f64 / 100.0; s.3 += 1; } }
            let (us, cycles) = (2..BLOCKS).map(|b| &v[b * 16..]).filter(|w| w[7] > w[5] && w[5] != 0).fold((0.0, 0.0), |s, w| (s.0 + (w[7] - w[5]) as f64 / 100.0, s.1 + (w[12].wrapping_sub(w[6]) & 0xFFFFF) as f64));
            if self.step % 25 == 24 && us > 0.0 { println!("  the card's clock: {:.0} MHz", cycles / us); }
            v.fill(0);
            if self.step % 50 == 49 && s.3 > 0 { let n = s.3 as f64; println!("  letter to answer {:.0} us, of which the card calculated {:.0} and waited {:.0} ({} times)", s.0 / n, s.1 / n, s.2 / n, s.3); }
        }
        if todo != 0 { let what = if todo & ROUTING != 0 { "shared expert, experts: down" } else { "streams" }; self.stamp(if odd { other(what) } else { what }); }
    }
}