// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! IVF_DISKANN_RQ disk-sector search benchmark with a reusable index.
//!
//! The index is built once (`--phase build`) and every later run only opens it
//! (`--phase search`), so a sweep over `ef` / rounds costs no extra build time.
//!
//! ```text
//! cargo run --release --example diskann_search_bench -- --phase build
//! cargo run --release --example diskann_search_bench -- --phase search --efs 100,200,400
//! ```

#![allow(clippy::print_stdout)]

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use arrow::array::RecordBatchIterator;
use arrow::array::{Array, ArrayRef, FixedSizeListArray, Float32Array, UInt64Array};
use arrow::record_batch::{RecordBatch, RecordBatchReader};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use clap::{Parser, ValueEnum};
use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::{WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance_index::IndexType;
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::diskann::{
    DiskannBuildParams, DiskannBuildPrecision, DiskannPageOrder, DiskannStorageType,
};
use lance_index::vector::ivf::IvfBuildParams;
use lance_linalg::distance::MetricType;
use rand::SeedableRng;
use rand::distr::{Distribution, StandardUniform};
use rand::rngs::StdRng;

const BASE_FILE: &str = "base.lance";
const VECTOR_COLUMN: &str = "vector";
const INDEX_NAME: &str = "ivf_diskann_rq";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Phase {
    /// Create the dataset and the index if missing, then exit.
    Build,
    /// Only search; reuse the existing dataset and index.
    Search,
    /// Build if missing, then search.
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BuildPrecision {
    F32,
    F16,
}

#[derive(Parser, Debug)]
#[command(about = "IVF_DISKANN_RQ search benchmark over a reusable index")]
struct Args {
    /// Directory holding `base.lance`; kept across runs.
    #[arg(long, default_value = "/tmp/diskann_search_bench")]
    work_dir: String,

    #[arg(long, default_value_t = 1_000_000)]
    nvecs: usize,

    #[arg(long, default_value_t = 1024)]
    dim: usize,

    /// IVF partition count. 1 forces the whole graph into one partition.
    #[arg(long, default_value_t = 1)]
    nlist: usize,

    #[arg(long, default_value_t = 3)]
    num_bits: u8,

    #[arg(long, default_value_t = 32)]
    graph_neighbors: usize,

    #[arg(long, default_value_t = 100)]
    l_build: usize,

    #[arg(long, default_value = "identity")]
    page_order: String,

    /// Precision of the in-memory vectors used while linking the graph.
    #[arg(long, value_enum, default_value = "f32")]
    build_precision: BuildPrecision,

    #[arg(long, default_value_t = 100)]
    k: usize,

    /// Comma separated `ef` values. Each is one search configuration.
    #[arg(long, default_value = "100,200,400")]
    efs: String,

    /// Search repetitions per `ef`; the index is never rebuilt between them.
    #[arg(long, default_value_t = 3)]
    rounds: usize,

    #[arg(long, default_value_t = 200)]
    num_queries: usize,

    #[arg(long, default_value_t = 10)]
    warmup: usize,

    /// Number of queries used for the brute-force recall check (0 disables it).
    #[arg(long, default_value_t = 10)]
    gt_queries: usize,

    #[arg(long, value_enum, default_value = "all")]
    phase: Phase,

    /// Rebuild the index even when one is present.
    #[arg(long)]
    force_build: bool,

    /// Write per-query top-k row ids here, to diff results across builds.
    #[arg(long)]
    result_dump: Option<String>,

    /// Number of clusters in the synthetic mixture. Uniform random vectors in
    /// 1024 dimensions have near-identical pairwise distances, so a graph index
    /// degenerates; clustered data behaves like real embeddings.
    #[arg(long, default_value_t = 1024)]
    clusters: usize,

    /// Relative distance from a cluster center, as a fraction of its norm.
    #[arg(long, default_value_t = 0.25)]
    noise: f32,

    /// Label used in printed rows (e.g. `before` / `after`).
    #[arg(long, default_value = "run")]
    label: String,
}

fn vector_schema(dim: usize) -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![Field::new(
        VECTOR_COLUMN,
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        ),
        false,
    )]))
}

/// Unit-norm random vectors, generated deterministically.
fn random_unit_vectors(rng: &mut StdRng, count: usize, dim: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(count * dim);
    for _ in 0..count {
        let mut norm = 0.0f32;
        for _ in 0..dim {
            let value: f32 = StandardUniform.sample(rng);
            let value = value * 2.0 - 1.0;
            norm += value * value;
            values.push(value);
        }
        let norm = norm.sqrt().max(f32::MIN_POSITIVE);
        let start = values.len() - dim;
        for value in &mut values[start..] {
            *value /= norm;
        }
    }
    values
}

/// Standard normal sample via the Irwin-Hall approximation (four uniforms).
fn standard_normal(rng: &mut StdRng) -> f32 {
    let mut sum = 0.0f32;
    for _ in 0..4 {
        let value: f32 = StandardUniform.sample(rng);
        sum += value;
    }
    // Mean 2, variance 4/12: shift to mean 0 and scale to unit variance.
    (sum - 2.0) * 3.0f32.sqrt()
}

/// Unit-norm cluster centers, deterministic for a given seed.
fn cluster_centers(rng: &mut StdRng, clusters: usize, dim: usize) -> Vec<f32> {
    random_unit_vectors(rng, clusters, dim)
}

/// Vectors drawn around the cluster centers, like embeddings of real text.
fn clustered_unit_vectors(
    rng: &mut StdRng,
    centers: &[f32],
    clusters: usize,
    count: usize,
    dim: usize,
    noise: f32,
) -> Vec<f32> {
    let sigma = noise / (dim as f32).sqrt();
    let mut values = Vec::with_capacity(count * dim);
    for _ in 0..count {
        let unit: f32 = StandardUniform.sample(rng);
        let cluster = ((unit * clusters as f32) as usize).min(clusters - 1);
        let center = &centers[cluster * dim..(cluster + 1) * dim];
        let mut norm = 0.0f32;
        for value in center {
            let value = value + sigma * standard_normal(rng);
            norm += value * value;
            values.push(value);
        }
        let norm = norm.sqrt().max(f32::MIN_POSITIVE);
        let start = values.len() - dim;
        for value in &mut values[start..] {
            *value /= norm;
        }
    }
    values
}

fn batch_from_values(values: &[f32], dim: usize) -> RecordBatch {
    let values = Float32Array::from(values.to_vec());
    let list = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        dim as i32,
        Arc::new(values),
        None,
    )
    .expect("fixed size list");
    RecordBatch::try_new(vector_schema(dim), vec![Arc::new(list) as ArrayRef]).expect("batch")
}

async fn build_dataset(args: &Args) -> Dataset {
    let work_dir = &args.work_dir;
    let nvecs = args.nvecs;
    let dim = args.dim;
    let path = std::path::Path::new(work_dir).join(BASE_FILE);
    let uri = path.to_string_lossy().to_string();
    if path.exists() {
        let dataset = Dataset::open(&uri).await.expect("open existing dataset");
        let rows = dataset.count_rows(None).await.expect("count rows");
        println!("[build] reusing dataset {uri} rows={rows}");
        return dataset;
    }

    println!(
        "[build] writing dataset {uri} rows={nvecs} dim={dim} clusters={} noise={}",
        args.clusters, args.noise
    );
    let started = Instant::now();
    let chunk = 65_536usize;
    let mut rng = StdRng::seed_from_u64(42);
    let centers = cluster_centers(&mut rng, args.clusters, dim);
    let mut batches: Vec<RecordBatch> = Vec::new();
    let mut written = 0usize;
    while written < nvecs {
        let rows = chunk.min(nvecs - written);
        let values =
            clustered_unit_vectors(&mut rng, &centers, args.clusters, rows, dim, args.noise);
        batches.push(batch_from_values(&values, dim));
        written += rows;
    }
    let schema = vector_schema(dim);
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        batches.into_iter().map(Ok),
        schema,
    ));
    let dataset = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: 4_000_000,
            ..Default::default()
        }),
    )
    .await
    .expect("write dataset");
    println!(
        "[build] dataset written in {:.1}s",
        started.elapsed().as_secs_f32()
    );
    dataset
}

async fn build_index(dataset: &mut Dataset, args: &Args) {
    let existing = dataset.load_indices().await.expect("load indices");
    let has_index = existing.iter().any(|index| index.name == INDEX_NAME);
    if has_index && !args.force_build {
        println!("[build] index {INDEX_NAME} already present, skipping build");
        return;
    }

    let diskann = DiskannBuildParams::default()
        .with_r(args.graph_neighbors)
        .with_l_build(args.l_build)
        .with_storage(DiskannStorageType::Disk)
        .with_page_order(DiskannPageOrder::parse(&args.page_order).expect("page order"))
        .with_build_precision(match args.build_precision {
            BuildPrecision::F32 => DiskannBuildPrecision::F32,
            BuildPrecision::F16 => DiskannBuildPrecision::F16,
        });
    let params = VectorIndexParams::with_ivf_diskann_rq_params(
        MetricType::L2,
        IvfBuildParams::new(args.nlist),
        diskann,
        RQBuildParams::with_rotation_type(args.num_bits, RQRotationType::Fast),
    );

    println!(
        "[build] building {INDEX_NAME}: nlist={} r={} l_build={} bits={} page_order={}",
        args.nlist, args.graph_neighbors, args.l_build, args.num_bits, args.page_order
    );
    let started = Instant::now();
    dataset
        .create_index(
            &[VECTOR_COLUMN],
            IndexType::Vector,
            Some(INDEX_NAME.to_string()),
            &params,
            true,
        )
        .await
        .expect("create index");
    println!(
        "[build] index built in {:.1}s",
        started.elapsed().as_secs_f32()
    );
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[rank]
}

/// Exact top-k row ids by brute force over the whole dataset.
async fn brute_force_ground_truth(
    dataset: &mut Dataset,
    queries: &[Vec<f32>],
    k: usize,
) -> Vec<HashSet<u64>> {
    println!("[gt] loading base vectors for exact ground truth");
    let started = Instant::now();
    let mut stream = dataset
        .scan()
        .project(&[VECTOR_COLUMN])
        .expect("project")
        .try_into_stream()
        .await
        .expect("scan stream");
    let mut all_values: Vec<f32> = Vec::new();
    while let Some(batch) = stream.try_next().await.expect("read batch") {
        let list = batch
            .column_by_name(VECTOR_COLUMN)
            .expect("vector column")
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .expect("fixed size list");
        let values = list
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("float values");
        all_values.extend_from_slice(values.values());
    }
    let dim = queries[0].len();
    let rows = all_values.len() / dim;
    println!(
        "[gt] loaded {rows} rows in {:.1}s",
        started.elapsed().as_secs_f32()
    );

    // One thread per query: each scans the base vectors once, so the wall time
    // is one pass over the data instead of one pass per query.
    let truth: Vec<HashSet<u64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = queries
            .iter()
            .map(|query| {
                let all_values = &all_values;
                scope.spawn(move || {
                    let mut heap: Vec<(f32, u64)> = Vec::with_capacity(k + 1);
                    for row in 0..rows {
                        let values = &all_values[row * dim..(row + 1) * dim];
                        let mut dist = 0.0f32;
                        for (a, b) in values.iter().zip(query.iter()) {
                            let diff = a - b;
                            dist += diff * diff;
                        }
                        if heap.len() < k {
                            heap.push((dist, row as u64));
                            if heap.len() == k {
                                heap.sort_by(|a, b| a.0.total_cmp(&b.0));
                            }
                        } else if dist < heap[k - 1].0 {
                            heap[k - 1] = (dist, row as u64);
                            heap.sort_by(|a, b| a.0.total_cmp(&b.0));
                        }
                    }
                    heap.into_iter().map(|(_, row)| row).collect::<HashSet<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("gt thread"))
            .collect()
    });
    println!(
        "[gt] ground truth ready in {:.1}s",
        started.elapsed().as_secs_f32()
    );
    truth
}

async fn row_ids_for_query(
    dataset: &mut Dataset,
    query: &[f32],
    k: usize,
    ef: usize,
    nlist: usize,
) -> Vec<u64> {
    let query = Float32Array::from(query.to_vec());
    let batch = dataset
        .scan()
        .with_row_id()
        .nearest(VECTOR_COLUMN, &query, k)
        .expect("nearest")
        .nprobes(nlist)
        .ef(ef)
        .try_into_batch()
        .await
        .expect("search batch");
    batch
        .column_by_name("_rowid")
        .expect("row id column")
        .as_any()
        .downcast_ref::<UInt64Array>()
        .expect("row ids")
        .values()
        .to_vec()
}

async fn run_search(args: &Args, dataset: &mut Dataset) {
    let dim = args.dim;
    // Same mixture as the base data, drawn with a different seed so queries are
    // near the data instead of uniformly spread over the whole sphere.
    let mut center_rng = StdRng::seed_from_u64(42);
    let centers = cluster_centers(&mut center_rng, args.clusters, dim);
    let mut rng = StdRng::seed_from_u64(7);
    let query_values = clustered_unit_vectors(
        &mut rng,
        &centers,
        args.clusters,
        args.num_queries,
        dim,
        args.noise,
    );
    let queries: Vec<Vec<f32>> = query_values
        .chunks_exact(dim)
        .map(<[f32]>::to_vec)
        .collect();

    let truth = if args.gt_queries > 0 {
        let used = args.gt_queries.min(queries.len());
        Some(brute_force_ground_truth(dataset, &queries[..used], args.k).await)
    } else {
        None
    };

    let efs: Vec<usize> = args
        .efs
        .split(',')
        .map(|value| value.trim().parse().expect("ef value"))
        .collect();

    println!(
        "[search] label={} queries={} k={} nlist={} rounds={}",
        args.label, args.num_queries, args.k, args.nlist, args.rounds
    );
    println!("label,ef,round,qps,p50_ms,p95_ms,mean_ms,recall,result_hash");

    let mut dump: Vec<String> = Vec::new();
    for round in 0..args.rounds {
        for &ef in &efs {
            // Warm up with distinct queries so the sector paths the measurement
            // will touch are resident, not just the one path of a single query.
            for i in 0..args.warmup {
                let query = &queries[i % queries.len()];
                let _ = row_ids_for_query(dataset, query, args.k, ef, args.nlist).await;
            }

            let mut latencies: Vec<f64> = Vec::with_capacity(queries.len());
            let mut found: Vec<HashSet<u64>> = Vec::with_capacity(queries.len());
            for query in &queries {
                let started = Instant::now();
                let ids = row_ids_for_query(dataset, query, args.k, ef, args.nlist).await;
                latencies.push(started.elapsed().as_secs_f64() * 1000.0);
                found.push(ids.into_iter().collect());
            }

            let mut sorted = latencies.clone();
            sorted.sort_by(f64::total_cmp);
            let p50 = percentile(&sorted, 0.5);
            let p95 = percentile(&sorted, 0.95);
            let mean = latencies.iter().sum::<f64>() / latencies.len() as f64;
            let qps = 1000.0 / mean;

            let recall = truth.as_ref().map(|truth| {
                let used = truth.len();
                let hits: usize = truth
                    .iter()
                    .zip(found.iter())
                    .map(|(expected, actual)| expected.intersection(actual).count())
                    .sum();
                hits as f64 / (used * args.k) as f64
            });
            let result_hash = {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                use std::hash::{Hash, Hasher};
                for ids in &found {
                    let mut ids: Vec<u64> = ids.iter().copied().collect();
                    ids.sort_unstable();
                    ids.hash(&mut hasher);
                }
                hasher.finish()
            };
            if round == 0 {
                for (index, ids) in found.iter().enumerate() {
                    let mut ids: Vec<u64> = ids.iter().copied().collect();
                    ids.sort_unstable();
                    dump.push(format!(
                        "ef={ef},q={index},ids={}",
                        ids.iter().map(u64::to_string).collect::<Vec<_>>().join(" ")
                    ));
                }
            }
            println!(
                "{},{},{},{:.2},{:.2},{:.2},{:.2},{},{}",
                args.label,
                ef,
                round,
                qps,
                p50,
                p95,
                mean,
                recall
                    .map(|value| format!("{value:.4}"))
                    .unwrap_or_else(|| "na".to_string()),
                result_hash
            );
        }
    }

    if let Some(path) = &args.result_dump {
        std::fs::write(path, dump.join("\n")).expect("write result dump");
        println!("[search] wrote per-query results to {path}");
    }
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    std::fs::create_dir_all(&args.work_dir).expect("create work dir");
    let uri = std::path::Path::new(&args.work_dir)
        .join(BASE_FILE)
        .to_string_lossy()
        .to_string();

    let mut dataset = if args.phase == Phase::Search && std::path::Path::new(&uri).exists() {
        let dataset = Dataset::open(&uri).await.expect("open dataset");
        println!(
            "[search] opened dataset {uri} rows={}",
            dataset.count_rows(None).await.expect("count rows")
        );
        dataset
    } else if args.phase == Phase::Search {
        panic!("dataset {uri} does not exist; run --phase build first");
    } else {
        build_dataset(&args).await
    };

    if args.phase != Phase::Search {
        build_index(&mut dataset, &args).await;
    }

    if args.phase != Phase::Build {
        // Reopen so the index is loaded from disk, the way a real query would.
        let mut dataset = Dataset::open(&uri).await.expect("reopen dataset");
        run_search(&args, &mut dataset).await;
    }
}
