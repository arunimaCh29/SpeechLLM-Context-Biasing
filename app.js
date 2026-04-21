// JSONL Comparison Tool
class JSONLComparisonTool {
    constructor() {
        this.file1Data = new Map();
        this.file2Data = new Map();
        this.file1Stats = null;
        this.file2Stats = null;
        
        // File inputs
        this.file1Input = document.getElementById('file1');
        this.file2Input = document.getElementById('file2');
        this.stats1Input = document.getElementById('stats1');
        this.stats2Input = document.getElementById('stats2');
        
        // Buttons
        this.loadButton = document.getElementById('loadFiles');
        this.clearButton = document.getElementById('clearFiles');
        this.downloadButton = null;
        
        // Display sections
        this.comparisonSection = document.getElementById('comparison-section');
        this.comparisonResults = document.getElementById('comparisonResults');
        this.totalSamples = document.getElementById('totalSamples');
        
        // Filter and export controls
        this.columnCheckboxes = new Map();
        this.selectedColumns = new Set([
            'sample_id', 'named_entity', 'ground_truth', 'predicted',
            'wer', 'ne_word_wer', 'ne_char_er', 'exact_match', 'matched_span'
        ]);
        
        this.init();
    }
    
    init() {
        this.file1Input.addEventListener('change', () => this.handleFileSelect());
        this.file2Input.addEventListener('change', () => this.handleFileSelect());
        this.stats1Input?.addEventListener('change', () => this.handleFileSelect());
        this.stats2Input?.addEventListener('change', () => this.handleFileSelect());
        this.loadButton.addEventListener('click', () => this.loadFiles());
        this.clearButton.addEventListener('click', () => this.clearFiles());
    }
    
    handleFileSelect() {
        // Enable load button if at least both JSONL files are selected
        const hasJsonlFiles = this.file1Input.files.length > 0 && this.file2Input.files.length > 0;
        this.loadButton.disabled = !hasJsonlFiles;
    }
    
    async loadFiles() {
        this.file1Data.clear();
        this.file2Data.clear();
        this.file1Stats = null;
        this.file2Stats = null;
        this.comparisonResults.innerHTML = '<p>Loading files...</p>';
        
        try {
            // Load JSONL files
            await this.loadJsonlFile(this.file1Input.files[0], this.file1Data);
            await this.loadJsonlFile(this.file2Input.files[0], this.file2Data);
            
            // Load stats files if provided
            if (this.stats1Input?.files.length > 0) {
                this.file1Stats = await this.loadStatsFile(this.stats1Input.files[0]);
            }
            if (this.stats2Input?.files.length > 0) {
                this.file2Stats = await this.loadStatsFile(this.stats2Input.files[0]);
            }
            
            this.displayComparison();
            
        } catch (error) {
            console.error('Error loading files:', error);
            this.comparisonResults.innerHTML = `<p class="error">Error loading files: ${error.message}</p>`;
        }
    }
    
    async loadJsonlFile(file, dataMap) {
        const content = await file.text();
        const lines = content.trim().split('\n').filter(line => line.trim());
        
        lines.forEach((line, index) => {
            try {
                const data = JSON.parse(line);
                if (data.sample_id) {
                    dataMap.set(data.sample_id, data);
                }
            } catch (e) {
                console.error(`Error parsing line ${index + 1}:`, e);
            }
        });
    }
    
    async loadStatsFile(file) {
        const content = await file.text();
        return JSON.parse(content);
    }
    
    // Normalize stats from file to consistent format
    normalizeStats(stats) {
        if (!stats) return null;
        
        // Check if this is the new format with files array and overall stats
        if (stats.files && Array.isArray(stats.files) && stats.overall) {
            return this.normalizeNewFormat(stats);
        }
        
        // Legacy format - single stats object
        return {
            // Sample info
            sampleCount: stats.sample_count ?? stats.sampleCount ?? null,
            
            // WER metrics
            avgWer: stats.avg_wer ?? stats.avgWer ?? null,
            aggWer: stats.agg_wer ?? stats.aggWer ?? null,
            medianWer: stats.median_wer ?? stats.medianWer ?? null,
            minWer: stats.min_wer ?? stats.minWer ?? null,
            maxWer: stats.max_wer ?? stats.maxWer ?? null,
            
            // Word-level errors
            totalSub: stats.total_sub ?? stats.totalSub ?? null,
            totalIns: stats.total_ins ?? stats.totalIns ?? null,
            totalDel: stats.total_del ?? stats.totalDel ?? null,
            totalRefWords: stats.total_ref_words ?? stats.totalRefWords ?? null,
            
            // Named Entity stats
            neTotalEntities: stats.ne_total_entities ?? stats.neTotalEntities ?? null,
            neExactMatches: stats.ne_exact_matches ?? stats.neExactMatches ?? null,
            neExactMatchRate: stats.ne_exact_match_rate ?? stats.neExactMatchRate ?? null,
            
            // NE Word WER
            neAggWordWer: stats.ne_agg_word_wer ?? stats.neAggWordWer ?? null,
            neAvgWordWer: stats.ne_avg_word_wer ?? stats.neAvgWordWer ?? null,
            neWordIns: stats.ne_word_ins ?? stats.neWordIns ?? null,
            neWordDel: stats.ne_word_del ?? stats.neWordDel ?? null,
            neWordSub: stats.ne_word_sub ?? stats.neWordSub ?? null,
            neRefWords: stats.ne_ref_words ?? stats.neRefWords ?? null,
            
            // NE Character Error
            neAggCharEr: stats.ne_agg_char_er ?? stats.neAggCharEr ?? null,
            neAvgCharEr: stats.ne_avg_char_er ?? stats.neAvgCharEr ?? null,
            neCharIns: stats.ne_char_ins ?? stats.neCharIns ?? null,
            neCharDel: stats.ne_char_del ?? stats.neCharDel ?? null,
            neCharSub: stats.ne_char_sub ?? stats.neCharSub ?? null,
            neRefChars: stats.ne_ref_chars ?? stats.neRefChars ?? null
        };
    }
    
    // Handle the new stats format with files array and overall stats
    normalizeNewFormat(stats) {
        const overall = stats.overall?.statistics || {};
        
        // Normalize per-file stats
        const fileStats = stats.files?.map(file => {
            const fileStat = file.statistics || {};
            return {
                fileName: file.file || '',
                baseName: file.base_name || '',
                modelName: file.model_name || '',
                sampleCount: file.sample_count || 0,
                // WER metrics
                avgWer: fileStat.avg_wer ?? null,
                aggWer: fileStat.agg_wer ?? null,
                medianWer: fileStat.median_wer ?? null,
                minWer: fileStat.min_wer ?? null,
                maxWer: fileStat.max_wer ?? null,
                // Word-level errors
                totalSub: fileStat.total_sub ?? null,
                totalIns: fileStat.total_ins ?? null,
                totalDel: fileStat.total_del ?? null,
                totalRefWords: fileStat.total_ref_words ?? null,
                // Named Entity stats
                neTotalEntities: fileStat.ne_total_entities ?? null,
                neExactMatches: fileStat.ne_exact_matches ?? null,
                neExactMatchRate: fileStat.ne_exact_match_rate ?? null,
                // NE Word WER
                neAggWordWer: fileStat.ne_agg_word_wer ?? null,
                neAvgWordWer: fileStat.ne_avg_word_wer ?? null,
                neWordIns: fileStat.ne_word_ins ?? null,
                neWordDel: fileStat.ne_word_del ?? null,
                neWordSub: fileStat.ne_word_sub ?? null,
                neRefWords: fileStat.ne_ref_words ?? null,
                // NE Character Error
                neAggCharEr: fileStat.ne_agg_char_er ?? null,
                neAvgCharEr: fileStat.ne_avg_char_er ?? null,
                neCharIns: fileStat.ne_char_ins ?? null,
                neCharDel: fileStat.ne_char_del ?? null,
                neCharSub: fileStat.ne_char_sub ?? null,
                neRefChars: fileStat.ne_ref_chars ?? null
            };
        }) || [];
        
        return {
            // Folder info
            folder: stats.folder || '',
            totalFiles: stats.total_files || 0,
            totalSamples: stats.total_samples || 0,
            
            // Overall stats (from the overall object)
            sampleCount: stats.overall?.sample_count || overall.sample_count || null,
            
            // WER metrics
            avgWer: overall.avg_wer ?? null,
            aggWer: overall.agg_wer ?? null,
            medianWer: overall.median_wer ?? null,
            minWer: overall.min_wer ?? null,
            maxWer: overall.max_wer ?? null,
            
            // Word-level errors
            totalSub: overall.total_sub ?? null,
            totalIns: overall.total_ins ?? null,
            totalDel: overall.total_del ?? null,
            totalRefWords: overall.total_ref_words ?? null,
            
            // Named Entity stats
            neTotalEntities: overall.ne_total_entities ?? null,
            neExactMatches: overall.ne_exact_matches ?? null,
            neExactMatchRate: overall.ne_exact_match_rate ?? null,
            
            // NE Word WER
            neAggWordWer: overall.ne_agg_word_wer ?? null,
            neAvgWordWer: overall.ne_avg_word_wer ?? null,
            neWordIns: overall.ne_word_ins ?? null,
            neWordDel: overall.ne_word_del ?? null,
            neWordSub: overall.ne_word_sub ?? null,
            neRefWords: overall.ne_ref_words ?? null,
            
            // NE Character Error
            neAggCharEr: overall.ne_agg_char_er ?? null,
            neAvgCharEr: overall.ne_avg_char_er ?? null,
            neCharIns: overall.ne_char_ins ?? null,
            neCharDel: overall.ne_char_del ?? null,
            neCharSub: overall.ne_char_sub ?? null,
            neRefChars: overall.ne_ref_chars ?? null,
            
            // Per-file stats for language breakdown (hidden by default)
            fileStats: fileStats,
            hasFileStats: fileStats.length > 0
        };
    }
    
    // Extract metrics from individual sample data
    extractMetrics(data) {
        if (!data) return null;
        
        return {
            wer: data.wer ?? data.wer_measure?.wer ?? null,
            mer: data.wer_measure?.mer ?? null,
            wil: data.wer_measure?.wil ?? null,
            wip: data.wer_measure?.wip ?? null,
            hits: data.wer_measure?.hits ?? null,
            substitutions: data.wer_measure?.substitutions ?? null,
            deletions: data.wer_measure?.deletions ?? null,
            insertions: data.wer_measure?.insertions ?? null,
            
            neWordWer: data.ne_wer?.word_wer ?? null,
            neWordIns: data.ne_wer?.word_ins ?? null,
            neWordDel: data.ne_wer?.word_del ?? null,
            neWordSub: data.ne_wer?.word_sub ?? null,
            neWordHits: data.ne_wer?.word_hits ?? null,
            neRefWords: data.ne_wer?.ref_words ?? null,
            
            neCharEr: data.ne_wer?.char_er ?? null,
            neCharIns: data.ne_wer?.char_ins ?? null,
            neCharDel: data.ne_wer?.char_del ?? null,
            neCharSub: data.ne_wer?.char_sub ?? null,
            neRefChars: data.ne_wer?.ref_chars ?? null,
            
            exactMatch: data.ne_wer?.exact_match ?? null,
            matchedSpan: data.ne_wer?.matched_span ?? null,
            
            namedEntity: data.named_entity ?? null,
            languageCode: data.language_code ?? null,
            audioPath: data.audio_path ?? null,
            audioDuration: data.audio_duration_ms ?? null,
            groundTruth: data.ground_truth ?? null,
            predicted: data.predicted ?? null
        };
    }
    
    displayComparison() {
        const allSampleIds = new Set([
            ...this.file1Data.keys(),
            ...this.file2Data.keys()
        ]);
        
        if (allSampleIds.size === 0) {
            this.comparisonResults.innerHTML = '<p>No valid data found in files.</p>';
            this.totalSamples.textContent = 'Total samples: 0';
            return;
        }
        
        this.totalSamples.textContent = `Total samples: ${allSampleIds.size}`;
        
        // Normalize stats from files
        const stats1 = this.normalizeStats(this.file1Stats);
        const stats2 = this.normalizeStats(this.file2Stats);
        
        // Build HTML
        let html = '';
        
        // Show stats comparison if stats files were loaded
        if (stats1 || stats2) {
            html += this.buildStatsFromFilesHTML(stats1, stats2);
        } else {
            html += '<div class="info-banner">💡 Tip: Upload stats JSON files for detailed statistics comparison.</div>';
        }
        
        // Build sample details table
        html += this.buildTableHTML(allSampleIds);
        
        this.comparisonResults.innerHTML = html;
        this.comparisonSection.classList.remove('hidden');
        
        // Initialize search and filter
        this.initializeTableControls();
    }
    
    buildStatsFromFilesHTML(stats1, stats2) {
        return `
            <div class="stats-container">
                <h3>📊 Statistics Comparison</h3>
                <div class="stats-grid">
                    ${this.buildStatsCard('File 1 (Reference)', stats1, 'file1-card')}
                    ${this.buildStatsCard('File 2 (Comparison)', stats2, 'file2-card')}
                </div>
            </div>
        `;
    }
    
    buildStatsCard(title, stats, cardClass) {
        if (!stats) {
            return `
                <div class="stats-card ${cardClass}">
                    <h4>📁 ${title}</h4>
                    <p class="no-stats">No stats file loaded</p>
                </div>
            `;
        }
        
        // Check if this is the new format with file stats
        const hasFileStats = stats.hasFileStats && stats.fileStats && stats.fileStats.length > 0;
        
        // Build folder info if available
        const folderInfo = stats.folder ? `
            <p class="folder-info">📂 ${stats.folder}</p>
            <p class="sample-count">Total: ${stats.totalSamples ?? stats.sampleCount ?? 'N/A'} samples across ${stats.totalFiles ?? 'N/A'} files</p>
        ` : `<p class="sample-count">Samples: ${stats.sampleCount ?? 'N/A'}</p>`;
        
        // Build per-language stats toggle if available
        const fileStatsToggle = hasFileStats ? `
            <button class="toggle-file-stats-btn" onclick="this.nextElementSibling.classList.toggle('hidden'); this.textContent = this.textContent.includes('Show') ? '🔽 Hide Per-Language Stats' : '📊 Show Per-Language Stats';">
                📊 Show Per-Language Stats
            </button>
            <div class="file-stats-container hidden">
                ${this.buildFileStatsTable(stats.fileStats)}
            </div>
        ` : '';
        
        return `
            <div class="stats-card ${cardClass}">
                <h4>📁 ${title}</h4>
                ${folderInfo}
                
                <div class="stats-section">
                    <h5>WER Metrics</h5>
                    <table class="stats-table">
                        <thead>
                            <tr>
                                <th>Metric</th>
                                <th>Value</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>Average WER</td>
                                <td class="avg-value">${stats.avgWer}</td>
                            </tr>
                            <tr>
                                <td>Aggregate WER</td>
                                <td>${stats.aggWer}</td>
                            </tr>
                            <tr>
                                <td>Median WER</td>
                                <td>${stats.medianWer}</td>
                            </tr>
                            <tr>
                                <td>Min / Max WER</td>
                                <td>${stats.minWer} / ${stats.maxWer}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                
                
                <div class="stats-section">
                    <h5>Named Entity Recognition</h5>
                    <table class="stats-table">
                        <tbody>
                            <tr>
                                <td>Total Entities</td>
                                <td>${stats.neTotalEntities ?? 'N/A'}</td>
                            </tr>
                            <tr>
                                <td>Exact Matches</td>
                                <td>${stats.neExactMatches ?? 'N/A'}</td>
                            </tr>
                            <tr>
                                <td>Exact Match Rate</td>
                                <td class="avg-value">${this.formatPercent(stats.neExactMatchRate)}</td>
                            </tr>
                            <tr>
                                <td>Avg Word WER</td>
                                <td class="avg-value">${stats.neAvgWordWer}</td>
                            </tr>
                            <tr>
                                <td>Agg Word WER</td>
                                <td>${stats.neAggWordWer}</td>
                            </tr>
                                <tr>
                                <td>Avg Char Error</td>
                                <td class="avg-value">${stats.neAvgCharEr}</td>
                            </tr>
                            <tr>
                                <td>Agg Char Error</td>
                                <td>${stats.neAggCharEr}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                
                ${fileStatsToggle}
                
            </div>
        `;
    }
    
    // Build per-language stats table
    buildFileStatsTable(fileStats) {
        if (!fileStats || fileStats.length === 0) return '';
        
        const rows = fileStats.map(file => `
            <tr>
                <td>${file.baseName || 'N/A'}</td>
                <td>${file.sampleCount}</td>
                <td class="avg-value">${file.avgWer?.toFixed(4) ?? 'N/A'}</td>
                <td>${file.aggWer?.toFixed(4) ?? 'N/A'}</td>
                <td class="avg-value">${this.formatPercent(file.neExactMatchRate)}</td>
                <td class="avg-value">${file.neAvgWordWer?.toFixed(4) ?? 'N/A'}</td>
                <td class="avg-value">${file.neAvgCharEr?.toFixed(4) ?? 'N/A'}</td>
            </tr>
        `).join('');
        
        return `
            <table class="stats-table file-stats-table">
                <thead>
                    <tr>
                        <th>Language</th>
                        <th>Samples</th>
                        <th>Avg WER</th>
                        <th>Agg WER</th>
                        <th>Exact Match</th>
                        <th>NE Avg WER</th>
                        <th>NE Avg CER</th>
                    </tr>
                </thead>
                <tbody>
                    ${rows}
                </tbody>
            </table>
        `;
    }
    
    buildDeltaCard(stats1, stats2) {
        if (!stats1 || !stats2) {
            return `
                <div class="stats-card delta-card">
                    <h4>📈 Difference</h4>
                    <p class="no-stats">Need both stats files to compare</p>
                </div>
            `;
        }
        
        return `
            <div class="stats-card delta-card">
                <h4>📈 Difference (File2 - File1)</h4>
                <p class="sample-count">Lower is better ↓ (except Exact Match Rate)</p>
                
                <div class="stats-section">
                    <h5>WER Metrics</h5>
                    <table class="stats-table">
                        <thead>
                            <tr>
                                <th>Metric</th>
                                <th>Δ Value</th>
                                <th>Status</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${this.createDeltaRow('Avg WER', stats1.avgWer, stats2.avgWer)}
                            ${this.createDeltaRow('Agg WER', stats1.aggWer, stats2.aggWer)}
                            ${this.createDeltaRow('Median WER', stats1.medianWer, stats2.medianWer)}
                        </tbody>
                    </table>
                </div>
                
                <div class="stats-section">
                    <h5>Word-Level Errors</h5>
                    <table class="stats-table">
                        <tbody>
                            ${this.createDeltaRow('Substitutions', stats1.totalSub, stats2.totalSub, false, true)}
                            ${this.createDeltaRow('Insertions', stats1.totalIns, stats2.totalIns, false, true)}
                            ${this.createDeltaRow('Deletions', stats1.totalDel, stats2.totalDel, false, true)}
                        </tbody>
                    </table>
                </div>
                
                <div class="stats-section">
                    <h5>Named Entity Metrics</h5>
                    <table class="stats-table">
                        <tbody>
                            ${this.createDeltaRow('Exact Match Rate', stats1.neExactMatchRate, stats2.neExactMatchRate, true)}
                            ${this.createDeltaRow('Avg NE Word WER', stats1.neAvgWordWer, stats2.neAvgWordWer)}
                            ${this.createDeltaRow('Agg NE Word WER', stats1.neAggWordWer, stats2.neAggWordWer)}
                            ${this.createDeltaRow('Avg NE Char Err', stats1.neAvgCharEr, stats2.neAvgCharEr)}
                            ${this.createDeltaRow('Agg NE Char Err', stats1.neAggCharEr, stats2.neAggCharEr)}
                        </tbody>
                    </table>
                </div>
                
                <div class="stats-section">
                    <h5>NE Error Counts</h5>
                    <table class="stats-table">
                        <tbody>
                            ${this.createDeltaRow('NE Word Sub', stats1.neWordSub, stats2.neWordSub, false, true)}
                            ${this.createDeltaRow('NE Word Ins', stats1.neWordIns, stats2.neWordIns, false, true)}
                            ${this.createDeltaRow('NE Word Del', stats1.neWordDel, stats2.neWordDel, false, true)}
                            ${this.createDeltaRow('NE Char Sub', stats1.neCharSub, stats2.neCharSub, false, true)}
                            ${this.createDeltaRow('NE Char Ins', stats1.neCharIns, stats2.neCharIns, false, true)}
                            ${this.createDeltaRow('NE Char Del', stats1.neCharDel, stats2.neCharDel, false, true)}
                        </tbody>
                    </table>
                </div>
            </div>
        `;
    }
    
    createDeltaRow(metricName, val1, val2, higherIsBetter = false, isCount = false) {
        if (val1 === null || val1 === undefined || val2 === null || val2 === undefined) {
            return `
                <tr>
                    <td>${metricName}</td>
                    <td>N/A</td>
                    <td><span class="status-neutral">—</span></td>
                </tr>
            `;
        }
        
        const delta = val2 - val1;
        const displayDelta = isCount ? delta : delta.toFixed(4);
        
        let statusClass, statusIcon;
        const threshold = isCount ? 0 : 0.0001;
        
        if (higherIsBetter) {
            if (delta > threshold) {
                statusClass = 'status-better';
                statusIcon = '✅ Better';
            } else if (delta < -threshold) {
                statusClass = 'status-worse';
                statusIcon = '❌ Worse';
            } else {
                statusClass = 'status-neutral';
                statusIcon = '➖ Same';
            }
        } else {
            if (delta < -threshold) {
                statusClass = 'status-better';
                statusIcon = '✅ Better';
            } else if (delta > threshold) {
                statusClass = 'status-worse';
                statusIcon = '❌ Worse';
            } else {
                statusClass = 'status-neutral';
                statusIcon = '➖ Same';
            }
        }
        
        const sign = delta > 0 ? '+' : '';
        
        return `
            <tr>
                <td>${metricName}</td>
                <td class="${statusClass}">${sign}${displayDelta}</td>
                <td><span class="${statusClass}">${statusIcon}</span></td>
            </tr>
        `;
    }
    
    buildTableHTML(allSampleIds) {
        const sortedSampleIds = Array.from(allSampleIds).sort();
        
        // Pagination settings - default page size
        const defaultPageSize = 100;
        const totalPages = Math.ceil(sortedSampleIds.length / defaultPageSize);
        
        let html = `
            <h3>📋 Sample Details</h3>
            <div class="table-controls">
                <input type="text" id="searchInput" placeholder="🔍 Search samples..." class="search-input">
                <select id="filterExactMatch" class="filter-select">
                    <option value="all">All Samples</option>
                    <option value="exact">✅ Exact Match Only</option>
                    <option value="mismatch">❌ Mismatch Only</option>
                </select>
                <button id="columnToggleBtn" class="toggle-btn" onclick="toggleColumnSelector()">📊 Columns</button>
                <button id="downloadFilterBtn" class="toggle-btn" onclick="toggleDownloadFilter()">🔽 Download Filter</button>
                <button id="downloadBtn" class="download-btn" onclick="downloadFilteredData()">💾 Download JSONL</button>
                <span class="results-count" id="resultsCount">${sortedSampleIds.length} samples</span>
            </div>
            
            <!-- Pagination Controls -->
            <div class="pagination-controls" id="paginationControls">
                <button class="pagination-btn" id="prevPageBtn" onclick="changePage(-1)">← Previous</button>
                <span class="page-info" id="pageInfo">Page <span id="currentPage">1</span> of ${totalPages}</span>
                <button class="pagination-btn" id="nextPageBtn" onclick="changePage(1)">Next →</button>
                <select id="pageSizeSelect" class="page-size-select" onchange="changePageSize()">
                    <option value="50">50 per page</option>
                    <option value="100" selected>100 per page</option>
                    <option value="200">200 per page</option>
                    <option value="500">500 per page</option>
                </select>
            </div>
            <input type="hidden" id="totalPages" value="${totalPages}">
            <input type="hidden" id="currentPageNum" value="1">
            
            <!-- Download Filter Panel -->
            <div id="downloadFilter" class="download-filter hidden">
                <div class="download-filter-header">
                    <h4>Download Filter Options</h4>
                    <button class="close-btn" onclick="toggleDownloadFilter()">✕</button>
                </div>
                <div class="download-filter-options">
                    <div class="filter-group">
                        <label>WER Range:</label>
                        <div class="range-inputs">
                            <input type="number" id="werMin" placeholder="Min" step="0.01" min="0">
                            <span>to</span>
                            <input type="number" id="werMax" placeholder="Max" step="0.01" min="0">
                        </div>
                    </div>
                    <div class="filter-group">
                        <label>NE Word WER Range:</label>
                        <div class="range-inputs">
                            <input type="number" id="neWerMin" placeholder="Min" step="0.01" min="0">
                            <span>to</span>
                            <input type="number" id="neWerMax" placeholder="Max" step="0.01" min="0">
                        </div>
                    </div>
                    <div class="filter-group">
                        <label>NE Char Error Range:</label>
                        <div class="range-inputs">
                            <input type="number" id="neCerMin" placeholder="Min" step="0.01" min="0">
                            <span>to</span>
                            <input type="number" id="neCerMax" placeholder="Max" step="0.01" min="0">
                        </div>
                    </div>
                    <div class="filter-group">
                        <label>Matched Entities:</label>
                        <select id="matchedEntitiesFilter" class="filter-select">
                            <option value="all">All Samples</option>
                            <option value="matched">✅ Matched Only</option>
                            <option value="unmatched">❌ Unmatched Only</option>
                        </select>
                    </div>
                    <div class="filter-group">
                        <label>Sample Limit:</label>
                        <input type="number" id="sampleLimit" placeholder="Max samples (0 for all)" min="0">
                    </div>
                    <div class="filter-group">
                        <label>
                            <input type="checkbox" id="onlyWithAudio"> Only samples with audio
                        </label>
                    </div>
                    <div class="filter-group">
                        <label>
                            <input type="checkbox" id="onlyWithNamedEntity"> Only samples with named entities
                        </label>
                    </div>
                </div>
                <div class="download-filter-actions">
                    <button onclick="applyDownloadFilter()">Apply Filter</button>
                    <button onclick="resetDownloadFilter()">Reset</button>
                    <button onclick="clearDownloadFilter()">Clear All</button>
                </div>
            </div>
            
            <!-- Column Selector Panel -->
            <div id="columnSelector" class="column-selector hidden">
                <div class="column-selector-header">
                    <h4>Select Columns to Display</h4>
                    <button class="close-btn" onclick="toggleColumnSelector()">✕</button>
                </div>
                <div class="column-options">
                    <label class="column-option">
                        <input type="checkbox" value="sample_id" checked onchange="updateColumnSelection('sample_id', this.checked)">
                        <span>Sample ID</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="named_entity" checked onchange="updateColumnSelection('named_entity', this.checked)">
                        <span>Named Entity</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="ground_truth" checked onchange="updateColumnSelection('ground_truth', this.checked)">
                        <span>Ground Truth</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="predicted" checked onchange="updateColumnSelection('predicted', this.checked)">
                        <span>Predicted</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="wer" checked onchange="updateColumnSelection('wer', this.checked)">
                        <span>WER</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="ne_word_wer" checked onchange="updateColumnSelection('ne_word_wer', this.checked)">
                        <span>NE Word WER</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="ne_char_er" checked onchange="updateColumnSelection('ne_char_er', this.checked)">
                        <span>NE Char Error</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="exact_match" checked onchange="updateColumnSelection('exact_match', this.checked)">
                        <span>Exact Match</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="matched_span" checked onchange="updateColumnSelection('matched_span', this.checked)">
                        <span>Matched Span</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="audio_path" checked onchange="updateColumnSelection('audio_path', this.checked)">
                        <span>Audio Path</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="audio_duration" checked onchange="updateColumnSelection('audio_duration', this.checked)">
                        <span>Audio Duration</span>
                    </label>
                    <label class="column-option">
                        <input type="checkbox" value="details" checked onchange="updateColumnSelection('details', this.checked)">
                        <span>Details</span>
                    </label>
                </div>
                <div class="column-selector-actions">
                    <button onclick="selectAllColumns()">Select All</button>
                    <button onclick="deselectAllColumns()">Deselect All</button>
                    <button onclick="resetColumns()">Reset</button>
                    <button onclick="applyColumnSelection()" class="apply-btn">Apply</button>
                </div>
            </div>
            
            <div class="table-wrapper">
            <table class="comparison-table" id="comparisonTable">
                <thead>
                    <tr>
                        ${this.selectedColumns.has('sample_id') ? '<th>Sample ID</th>' : ''}
                        ${this.selectedColumns.has('named_entity') ? '<th>Named Entity</th>' : ''}
                        ${this.selectedColumns.has('ground_truth') ? '<th>Ground Truth</th>' : ''}
                        ${this.selectedColumns.has('predicted') ? '<th>Transcription</th>' : ''}
                        ${this.selectedColumns.has('wer') ? '<th>WER</th>' : ''}
                        ${this.selectedColumns.has('ne_word_wer') ? '<th>NE Word WER</th>' : ''}
                        ${this.selectedColumns.has('ne_char_er') ? '<th>NE Char Err</th>' : ''}
                        ${this.selectedColumns.has('exact_match') ? '<th>Exact Match</th>' : ''}
                        ${this.selectedColumns.has('matched_span') ? '<th>Matched Span</th>' : ''}
                        ${this.selectedColumns.has('audio_path') ? '<th>Audio Path</th>' : ''}
                        ${this.selectedColumns.has('audio_duration') ? '<th>Duration (ms)</th>' : ''}
                        ${this.selectedColumns.has('details') ? '<th>Details</th>' : ''}
                    </tr>
                </thead>
                <tbody>
        `;
        
        // Get current page info
        const currentPage = parseInt(document.getElementById('currentPageNum')?.value || '1');
        const pageSize = parseInt(document.getElementById('pageSizeSelect')?.value || '100');
        const startIndex = (currentPage - 1) * pageSize;
        const endIndex = startIndex + pageSize;
        const pageSampleIds = sortedSampleIds.slice(startIndex, endIndex);
        
        pageSampleIds.forEach((sampleId, index) => {
            const data1 = this.file1Data.get(sampleId);
            const data2 = this.file2Data.get(sampleId);
            
            const m1 = this.extractMetrics(data1);
            const m2 = this.extractMetrics(data2);
            
            const wer1 = m1 ? this.formatValue(m1.wer) : 'N/A';
            const wer2 = m2 ? this.formatValue(m2.wer) : 'N/A';
            
            const neWordWer1 = m1 ? this.formatValue(m1.neWordWer) : 'N/A';
            const neWordWer2 = m2 ? this.formatValue(m2.neWordWer) : 'N/A';
            
            const neCharEr1 = m1 ? this.formatValue(m1.neCharEr) : 'N/A';
            const neCharEr2 = m2 ? this.formatValue(m2.neCharEr) : 'N/A';
            
            const exactMatch1 = m1?.exactMatch;
            const exactMatch2 = m2?.exactMatch;
            
            const groundTruth1 = m1 ? this.escapeHtml(m1.groundTruth || '') : '';
            const groundTruth2 = m2 ? this.escapeHtml(m2.groundTruth || '') : '';
            
            const predicted1 = m1 ? this.escapeHtml(m1.predicted || '') : '';
            const predicted2 = m2 ? this.escapeHtml(m2.predicted || '') : '';
            
            const namedEntity1 = m1 ? this.escapeHtml(m1.namedEntity || '') : '';
            const namedEntity2 = m2 ? this.escapeHtml(m2.namedEntity || '') : '';
            
            const matchedSpan1 = m1 ? this.escapeHtml(m1.matchedSpan || '') : '';
            const matchedSpan2 = m2 ? this.escapeHtml(m2.matchedSpan || '') : '';
            
            const audioPath = m1?.audioPath || m2?.audioPath || '';
            const audioDuration = m1?.audioDuration || m2?.audioDuration || '';
            
            const hasExactMatch = exactMatch1 === true || exactMatch2 === true;
            const hasMismatch = exactMatch1 === false || exactMatch2 === false;
            const rowClass = hasExactMatch && !hasMismatch ? 'exact-match-row' : hasMismatch ? 'mismatch-row' : '';
            
            html += `
                <tr class="${rowClass}" data-exact-match="${hasExactMatch}" data-mismatch="${hasMismatch}">
                    ${this.selectedColumns.has('sample_id') ? `
                    <td class="sample-id">
                        <span class="sample-id-text">${this.escapeHtml(sampleId)}</span>
                        ${audioPath ? `<button class="play-audio-btn" title="Play Audio" data-audio-path="${this.escapeHtml(audioPath)}"></button>` : ''}
                    </td>` : ''}
                    ${this.selectedColumns.has('named_entity') ? `
                    <td class="named-entity-cell">
                        <div class="ne-info">
                            <span class="ne-label">Entity:</span> ${this.combineValues(namedEntity1, namedEntity2)}
                        </div>
                        <div class="ne-info">
                            <span class="ne-label">Matched:</span> ${this.combineValues(matchedSpan1, matchedSpan2)}
                        </div>
                    </td>` : ''}
                    ${this.selectedColumns.has('ground_truth') ? `
                    <td class="wrap-text">${this.createAccordion('gt', 'Ground Truth', groundTruth1, groundTruth2)}</td>` : ''}
                    ${this.selectedColumns.has('predicted') ? `
                    <td class="wrap-text">${this.createAccordion('pred', 'Predicted', predicted1, predicted2)}</td>` : ''}
                    ${this.selectedColumns.has('wer') ? `
                    <td class="metric-cell">${this.createMetricComparison(wer1, wer2)}</td>` : ''}
                    ${this.selectedColumns.has('ne_word_wer') ? `
                    <td class="metric-cell">${this.createMetricComparison(neWordWer1, neWordWer2)}</td>` : ''}
                    ${this.selectedColumns.has('ne_char_er') ? `
                    <td class="metric-cell">${this.createMetricComparison(neCharEr1, neCharEr2)}</td>` : ''}
                    ${this.selectedColumns.has('exact_match') ? `
                    <td class="metric-cell">${this.createExactMatchDisplay(exactMatch1, exactMatch2)}</td>` : ''}
                    ${this.selectedColumns.has('matched_span') ? `
                    <td class="metric-cell">${this.combineValues(matchedSpan1, matchedSpan2)}</td>` : ''}
                    ${this.selectedColumns.has('audio_path') ? `
                    <td class="audio-path-cell">${audioPath ? `<a href="#" class="audio-link" data-audio-path="${audioPath}" title="${audioPath}">🎵 Play</a>` : 'N/A'}</td>` : ''}
                    ${this.selectedColumns.has('audio_duration') ? `
                    <td class="metric-cell">${audioDuration ? audioDuration + ' ms' : 'N/A'}</td>` : ''}
                    ${this.selectedColumns.has('details') ? `
                    <td class="details-cell">${this.createDetailsButton(data1, data2, sampleId)}</td>` : ''}
                </tr>
            `;
        });
        
        html += '</tbody></table></div>';
        return html;
    }
    
    initializeTableControls() {
        const searchInput = document.getElementById('searchInput');
        const filterSelect = document.getElementById('filterExactMatch');
        const resultsCount = document.getElementById('resultsCount');
        
        const updateResultsCount = () => {
            const visibleRows = document.querySelectorAll('#comparisonTable tbody tr:not([style*="display: none"])');
            resultsCount.textContent = `${visibleRows.length} samples`;
        };
        
        searchInput?.addEventListener('input', (e) => {
            const searchTerm = e.target.value.toLowerCase();
            const rows = document.querySelectorAll('#comparisonTable tbody tr');
            rows.forEach(row => {
                const text = row.textContent.toLowerCase();
                const matchesSearch = text.includes(searchTerm);
                const currentDisplay = row.style.display;
                
                // Check filter state
                const filter = filterSelect.value;
                const isExact = row.dataset.exactMatch === 'true';
                const isMismatch = row.dataset.mismatch === 'true';
                
                let matchesFilter = true;
                if (filter === 'exact') matchesFilter = isExact && !isMismatch;
                if (filter === 'mismatch') matchesFilter = isMismatch;
                
                row.style.display = (matchesSearch && matchesFilter) ? '' : 'none';
            });
            updateResultsCount();
        });
        
        filterSelect?.addEventListener('change', (e) => {
            const filter = e.target.value;
            const searchTerm = searchInput.value.toLowerCase();
            const rows = document.querySelectorAll('#comparisonTable tbody tr');
            
            rows.forEach(row => {
                const isExact = row.dataset.exactMatch === 'true';
                const isMismatch = row.dataset.mismatch === 'true';
                const text = row.textContent.toLowerCase();
                const matchesSearch = !searchTerm || text.includes(searchTerm);
                
                let matchesFilter = true;
                if (filter === 'exact') matchesFilter = isExact && !isMismatch;
                if (filter === 'mismatch') matchesFilter = isMismatch;
                
                row.style.display = (matchesSearch && matchesFilter) ? '' : 'none';
            });
            updateResultsCount();
        });
    }
    
    // Method to get filtered data for download
    getFilteredData() {
        const searchInput = document.getElementById('searchInput');
        const filterSelect = document.getElementById('filterExactMatch');
        const searchTerm = searchInput ? searchInput.value.toLowerCase() : '';
        const filter = filterSelect ? filterSelect.value : 'all';
        
        // Get download filter values
        const werMin = document.getElementById('werMin') ? parseFloat(document.getElementById('werMin').value) || null : null;
        const werMax = document.getElementById('werMax') ? parseFloat(document.getElementById('werMax').value) || null : null;
        const neWerMin = document.getElementById('neWerMin') ? parseFloat(document.getElementById('neWerMin').value) || null : null;
        const neWerMax = document.getElementById('neWerMax') ? parseFloat(document.getElementById('neWerMax').value) || null : null;
        const neCerMin = document.getElementById('neCerMin') ? parseFloat(document.getElementById('neCerMin').value) || null : null;
        const neCerMax = document.getElementById('neCerMax') ? parseFloat(document.getElementById('neCerMax').value) || null : null;
        const matchedEntitiesFilter = document.getElementById('matchedEntitiesFilter') ? document.getElementById('matchedEntitiesFilter').value : 'all';
        const sampleLimit = document.getElementById('sampleLimit') ? parseInt(document.getElementById('sampleLimit').value) || 0 : 0;
        const onlyWithAudio = document.getElementById('onlyWithAudio') ? document.getElementById('onlyWithAudio').checked : false;
        const onlyWithNamedEntity = document.getElementById('onlyWithNamedEntity') ? document.getElementById('onlyWithNamedEntity').checked : false;
        
        const allSampleIds = new Set([
            ...this.file1Data.keys(),
            ...this.file2Data.keys()
        ]);
        
        const filteredData = [];
        let count = 0;
        
        Array.from(allSampleIds).sort().forEach(sampleId => {
            // Check sample limit
            if (sampleLimit > 0 && count >= sampleLimit) return;
            
            const data1 = this.file1Data.get(sampleId);
            const data2 = this.file2Data.get(sampleId);
            
            const m1 = this.extractMetrics(data1);
            const m2 = this.extractMetrics(data2);
            
            const exactMatch1 = m1?.exactMatch;
            const exactMatch2 = m2?.exactMatch;
            
            const hasExactMatch = exactMatch1 === true || exactMatch2 === true;
            const hasMismatch = exactMatch1 === false || exactMatch2 === false;
            
            // Apply table filters
            let matchesFilter = true;
            if (filter === 'exact') matchesFilter = hasExactMatch && !hasMismatch;
            if (filter === 'mismatch') matchesFilter = hasMismatch;
            
            // Apply search
            const searchText = `${sampleId} ${m1?.namedEntity || ''} ${m2?.namedEntity || ''} ${m1?.groundTruth || ''} ${m2?.groundTruth || ''} ${m1?.predicted || ''} ${m2?.predicted || ''}`.toLowerCase();
            const matchesSearch = !searchTerm || searchText.includes(searchTerm);
            
            // Apply download-specific filters
            let matchesDownloadFilter = true;
            
            // WER range filter
            if (werMin !== null || werMax !== null) {
                const wer1 = m1?.wer;
                const wer2 = m2?.wer;
                if (wer1 !== null) {
                    if (werMin !== null && wer1 < werMin) matchesDownloadFilter = false;
                    if (werMax !== null && wer1 > werMax) matchesDownloadFilter = false;
                }
                if (wer2 !== null) {
                    if (werMin !== null && wer2 < werMin) matchesDownloadFilter = false;
                    if (werMax !== null && wer2 > werMax) matchesDownloadFilter = false;
                }
            }
            
            // NE Word WER range filter
            if (neWerMin !== null || neWerMax !== null) {
                const neWer1 = m1?.neWordWer;
                const neWer2 = m2?.neWordWer;
                if (neWer1 !== null) {
                    if (neWerMin !== null && neWer1 < neWerMin) matchesDownloadFilter = false;
                    if (neWerMax !== null && neWer1 > neWerMax) matchesDownloadFilter = false;
                }
                if (neWer2 !== null) {
                    if (neWerMin !== null && neWer2 < neWerMin) matchesDownloadFilter = false;
                    if (neWerMax !== null && neWer2 > neWerMax) matchesDownloadFilter = false;
                }
            }
            
            // NE Char Error range filter
            if (neCerMin !== null || neCerMax !== null) {
                const neCer1 = m1?.neCharEr;
                const neCer2 = m2?.neCharEr;
                if (neCer1 !== null) {
                    if (neCerMin !== null && neCer1 < neCerMin) matchesDownloadFilter = false;
                    if (neCerMax !== null && neCer1 > neCerMax) matchesDownloadFilter = false;
                }
                if (neCer2 !== null) {
                    if (neCerMin !== null && neCer2 < neCerMin) matchesDownloadFilter = false;
                    if (neCerMax !== null && neCer2 > neCerMax) matchesDownloadFilter = false;
                }
            }
            
            // Matched entities filter
            if (matchedEntitiesFilter !== 'all') {
                const hasMatchedSpan1 = m1?.matchedSpan && m1.matchedSpan.trim() !== '';
                const hasMatchedSpan2 = m2?.matchedSpan && m2.matchedSpan.trim() !== '';
                const hasMatched = hasMatchedSpan1 || hasMatchedSpan2;
                
                if (matchedEntitiesFilter === 'matched' && !hasMatched) {
                    matchesDownloadFilter = false;
                } else if (matchedEntitiesFilter === 'unmatched' && hasMatched) {
                    matchesDownloadFilter = false;
                }
            }
            
            // Audio filter
            if (onlyWithAudio) {
                const audioPath = m1?.audioPath || m2?.audioPath;
                if (!audioPath) matchesDownloadFilter = false;
            }
            
            // Named entity filter
            if (onlyWithNamedEntity) {
                const namedEntity1 = m1?.namedEntity;
                const namedEntity2 = m2?.namedEntity;
                if (!namedEntity1 && !namedEntity2) matchesDownloadFilter = false;
            }
            
            if (matchesFilter && matchesSearch && matchesDownloadFilter) {
                const entry = {};
                
                // Only add sample_id if it's selected
                if (this.selectedColumns.has('sample_id')) {
                    entry.sample_id = sampleId;
                }
                
                // Only add selected columns
                if (this.selectedColumns.has('named_entity')) {
                    entry.named_entity = m1?.namedEntity || null;
                    entry.matched_span_file1 = m1?.matchedSpan || null;
                    entry.matched_span_file2 = m2?.matchedSpan || null;
                }
                
                if (this.selectedColumns.has('ground_truth')) {
                    entry.ground_truth = m1?.groundTruth || null;
                }
                
                if (this.selectedColumns.has('predicted')) {
                    entry.predicted_file1 = m1?.predicted || null;
                    entry.predicted_file2 = m2?.predicted || null;
                }
                
                if (this.selectedColumns.has('wer')) {
                    entry.wer_file1 = m1?.wer || null;
                    entry.wer_file2 = m2?.wer || null;
                }
                
                if (this.selectedColumns.has('ne_word_wer')) {
                    entry.ne_word_wer_file1 = m1?.neWordWer || null;
                    entry.ne_word_wer_file2 = m2?.neWordWer || null;
                }
                
                if (this.selectedColumns.has('ne_char_er')) {
                    entry.ne_char_er_file1 = m1?.neCharEr || null;
                    entry.ne_char_er_file2 = m2?.neCharEr || null;
                }
                
                if (this.selectedColumns.has('exact_match')) {
                    entry.exact_match_file1 = m1?.exactMatch || null;
                    entry.exact_match_file2 = m2?.exactMatch || null;
                }
                

                
                // Only add additional metrics if details column is selected
                if (this.selectedColumns.has('details')) {
                    if (m1) {
                        entry.language_code = m1.languageCode || null;
                        entry.audio_path = m1.audioPath || null;
                        entry.audio_duration_ms = m1.audioDuration || null;
                        entry.mer_file1 = m1.mer || null;
                        entry.wil_file1 = m1.wil || null;
                        entry.wip_file1 = m1.wip || null;
                        entry.hits_file1 = m1.hits || null;
                        entry.substitutions_file1 = m1.substitutions || null;
                        entry.deletions_file1 = m1.deletions || null;
                        entry.insertions_file1 = m1.insertions || null;
                        entry.ne_word_hits_file1 = m1.neWordHits || null;
                        entry.ne_word_sub_file1 = m1.neWordSub || null;
                        entry.ne_word_del_file1 = m1.neWordDel || null;
                        entry.ne_word_ins_file1 = m1.neWordIns || null;
                        entry.ne_ref_words_file1 = m1.neRefWords || null;
                        entry.ne_char_sub_file1 = m1.neCharSub || null;
                        entry.ne_char_del_file1 = m1.neCharDel || null;
                        entry.ne_char_ins_file1 = m1.neCharIns || null;
                        entry.ne_ref_chars_file1 = m1.neRefChars || null;
                        entry.matched_span_file1 = m1.matchedSpan || null;
                    }
                    
                    if (m2) {
                        entry.mer_file2 = m2.mer || null;
                        entry.wil_file2 = m2.wil || null;
                        entry.wip_file2 = m2.wip || null;
                        entry.hits_file2 = m2.hits || null;
                        entry.substitutions_file2 = m2.substitutions || null;
                        entry.deletions_file2 = m2.deletions || null;
                        entry.insertions_file2 = m2.insertions || null;
                        entry.ne_word_hits_file2 = m2.neWordHits || null;
                        entry.ne_word_sub_file2 = m2.neWordSub || null;
                        entry.ne_word_del_file2 = m2.neWordDel || null;
                        entry.ne_word_ins_file2 = m2.neWordIns || null;
                        entry.ne_ref_words_file2 = m2.neRefWords || null;
                        entry.ne_char_sub_file2 = m2.neCharSub || null;
                        entry.ne_char_del_file2 = m2.neCharDel || null;
                        entry.ne_char_ins_file2 = m2.neCharIns || null;
                        entry.ne_ref_chars_file2 = m2.neRefChars || null;
                        entry.matched_span_file2 = m2.matchedSpan || null;
                    }
                }
                
                filteredData.push(entry);
                count++;
            }
        });
        
        return filteredData;
    }
    
    createMetricComparison(val1, val2) {
        const v1 = parseFloat(val1);
        const v2 = parseFloat(val2);
        
        let class1 = '', class2 = '';
        
        if (!isNaN(v1) && !isNaN(v2)) {
            if (v1 < v2) {
                class1 = 'better-value';
                class2 = 'worse-value';
            } else if (v2 < v1) {
                class1 = 'worse-value';
                class2 = 'better-value';
            } else {
                class1 = 'same-value';
                class2 = 'same-value';
            }
        }
        
        return `
            <div class="metric-comparison">
                <span class="file1-metric ${class1}" title="File 1">${val1}</span>
                <span class="metric-separator">/</span>
                <span class="file2-metric ${class2}" title="File 2">${val2}</span>
            </div>
        `;
    }
    
    createExactMatchDisplay(match1, match2) {
        const icon1 = match1 === true ? '✅' : match1 === false ? '❌' : '—';
        const icon2 = match2 === true ? '✅' : match2 === false ? '❌' : '—';
        
        return `
            <div class="exact-match-display">
                <span class="file1-metric" title="File 1">${icon1}</span>
                <span class="metric-separator">/</span>
                <span class="file2-metric" title="File 2">${icon2}</span>
            </div>
        `;
    }
    
    createDetailsButton(data1, data2, sampleId) {
        const detailsId = `details-${sampleId.replace(/[^a-zA-Z0-9]/g, '_')}`;
        
        return `
            <button class="details-btn" onclick="toggleDetails('${detailsId}')">📋</button>
            <div id="${detailsId}" class="details-panel hidden">
                <div class="details-header">
                    <h4>Sample: ${this.escapeHtml(sampleId)}</h4>
                    <button class="close-btn" onclick="toggleDetails('${detailsId}')">✕</button>
                </div>
                <div class="details-content">
                    <div class="details-column">
                        <h5>File 1</h5>
                        ${data1 ? this.formatDetailsPanel(data1) : '<p>No data</p>'}
                    </div>
                    <div class="details-column">
                        <h5>File 2</h5>
                        ${data2 ? this.formatDetailsPanel(data2) : '<p>No data</p>'}
                    </div>
                </div>
            </div>
        `;
    }
    
    formatDetailsPanel(data) {
        const m = this.extractMetrics(data);
        if (!m) return '<p>No metrics</p>';
        
        return `
            <table class="details-table">
                <tr><td>Language</td><td>${m.languageCode || 'N/A'}</td></tr>
                <tr><td>Audio Duration</td><td>${m.audioDuration ? (m.audioDuration / 1000).toFixed(2) + 's' : 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>WER Metrics</strong></td></tr>
                <tr><td>WER</td><td>${this.formatValue(m.wer)}</td></tr>
                <tr><td>MER</td><td>${this.formatValue(m.mer)}</td></tr>
                <tr><td>WIL</td><td>${this.formatValue(m.wil)}</td></tr>
                <tr><td>WIP</td><td>${this.formatValue(m.wip)}</td></tr>
                <tr><td>Hits / Sub / Del / Ins</td><td>${m.hits ?? 'N/A'} / ${m.substitutions ?? 'N/A'} / ${m.deletions ?? 'N/A'} / ${m.insertions ?? 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>NE Word Metrics</strong></td></tr>
                <tr><td>NE Word WER</td><td>${this.formatValue(m.neWordWer)}</td></tr>
                <tr><td>Hits / Sub / Del / Ins</td><td>${m.neWordHits ?? 'N/A'} / ${m.neWordSub ?? 'N/A'} / ${m.neWordDel ?? 'N/A'} / ${m.neWordIns ?? 'N/A'}</td></tr>
                <tr><td>Ref Words</td><td>${m.neRefWords ?? 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>NE Char Metrics</strong></td></tr>
                <tr><td>NE Char Error</td><td>${this.formatValue(m.neCharEr)}</td></tr>
                <tr><td>Sub / Del / Ins</td><td>${m.neCharSub ?? 'N/A'} / ${m.neCharDel ?? 'N/A'} / ${m.neCharIns ?? 'N/A'}</td></tr>
                <tr><td>Ref Chars</td><td>${m.neRefChars ?? 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>Match Info</strong></td></tr>
                <tr><td>Exact Match</td><td>${m.exactMatch === true ? '✅ Yes' : m.exactMatch === false ? '❌ No' : 'N/A'}</td></tr>
                <tr><td>Matched Span</td><td>${m.matchedSpan || 'N/A'}</td></tr>
            </table>
        `;
    }
    
    createAccordion(id, label, val1, val2) {
        const combined = this.combineValues(val1, val2);
        return `
            <details class="accordion">
                <summary>${label}</summary>
                <div class="accordion-content">${combined}</div>
            </details>
        `;
    }
    
    combineValues(val1, val2) {
        if (!val1 && !val2) return '<span class="na-value">N/A</span>';
        if (!val1) return `<div class="file-value file2"><span class="file-tag">F2:</span> ${val2}</div>`;
        if (!val2) return `<div class="file-value file1"><span class="file-tag">F1:</span> ${val1}</div>`;
        if (val1 === val2) return `<span class="same-value-text">${val1}</span>`;
        return `
            <div class="file-value file1"><span class="file-tag">F1:</span> ${val1}</div>
            <div class="file-value file2"><span class="file-tag">F2:</span> ${val2}</div>
        `;
    }
    
    formatValue(value) {
        if (value === undefined || value === null) return 'N/A';
        if (typeof value === 'number') {
            return value.toFixed(4);
        }
        return String(value);
    }
    
    formatPercent(value) {
        if (value === undefined || value === null) return 'N/A';
        if (typeof value === 'number') {
            return (value * 100).toFixed(2) + '%';
        }
        return String(value);
    }
    
    escapeHtml(text) {
        if (!text) return '';
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
    
    clearFiles() {
        this.file1Input.value = '';
        this.file2Input.value = '';
        if (this.stats1Input) this.stats1Input.value = '';
        if (this.stats2Input) this.stats2Input.value = '';
        this.file1Data.clear();
        this.file2Data.clear();
        this.file1Stats = null;
        this.file2Stats = null;
        this.comparisonResults.innerHTML = '';
        this.totalSamples.textContent = 'Total samples: 0';
        this.comparisonSection.classList.add('hidden');
        this.loadButton.disabled = true;
        this.stopAudio();
    }
    
    stopAudio() {
        if (this.currentAudio) {
            this.currentAudio.pause();
            this.currentAudio = null;
        }
        const playingBtns = document.querySelectorAll('.play-audio-btn.playing');
        playingBtns.forEach(btn => btn.classList.remove('playing'));
    }
}

// Global function for toggling details
function toggleDetails(id) {
    const panel = document.getElementById(id);
    if (panel) {
        panel.classList.toggle('hidden');
    }
}

// Global functions for pagination
function changePage(delta) {
    const currentPageEl = document.getElementById('currentPageNum');
    const totalPagesEl = document.getElementById('totalPages');
    const pageSizeSelect = document.getElementById('pageSizeSelect');
    
    if (!currentPageEl || !totalPagesEl) return;
    
    let currentPage = parseInt(currentPageEl.value);
    const totalPages = parseInt(totalPagesEl.value);
    const pageSize = parseInt(pageSizeSelect?.value || '100');
    
    const app = window.jsonlComparisonApp;
    if (!app) return;
    
    // Get total sample count
    const totalSamples = app.file1Data.size + app.file2Data.size;
    const newTotalPages = Math.ceil(totalSamples / pageSize);
    
    currentPage += delta;
    
    if (currentPage < 1) currentPage = 1;
    if (currentPage > newTotalPages) currentPage = newTotalPages;
    
    currentPageEl.value = currentPage;
    document.getElementById('totalPages').value = newTotalPages;
    document.getElementById('currentPage').textContent = currentPage;
    document.getElementById('pageInfo').innerHTML = `Page <span id="currentPage">${currentPage}</span> of ${newTotalPages}`;
    
    // Re-render the table
    app.displayComparison();
}

function changePageSize() {
    const pageSizeSelect = document.getElementById('pageSizeSelect');
    const currentPageEl = document.getElementById('currentPageNum');
    
    if (!pageSizeSelect || !currentPageEl) return;
    
    const pageSize = parseInt(pageSizeSelect.value);
    const app = window.jsonlComparisonApp;
    if (!app) return;
    
    const totalSamples = app.file1Data.size + app.file2Data.size;
    const totalPages = Math.ceil(totalSamples / pageSize);
    
    // Reset to page 1 when changing page size
    currentPageEl.value = 1;
    document.getElementById('totalPages').value = totalPages;
    document.getElementById('currentPage').textContent = '1';
    document.getElementById('pageInfo').innerHTML = `Page <span id="currentPage">1</span> of ${totalPages}`;
    
    // Re-render the table
    app.displayComparison();
}

// Global functions for column selection and download
function toggleColumnSelector() {
    const selector = document.getElementById('columnSelector');
    if (selector) {
        const isHidden = selector.classList.contains('hidden');
        if (isHidden) {
            // About to show - update checkboxes to match current selection
            const app = window.jsonlComparisonApp;
            if (app) {
                const checkboxes = selector.querySelectorAll('input[type="checkbox"]');
                checkboxes.forEach(cb => {
                    cb.checked = app.selectedColumns.has(cb.value);
                });
            }
        }
        selector.classList.toggle('hidden');
        
        // When closing, apply the selection
        if (!isHidden) {
            applyColumnSelection();
        }
    }
}

function toggleDownloadFilter() {
    const filter = document.getElementById('downloadFilter');
    if (filter) {
        filter.classList.toggle('hidden');
    }
}

function updateColumnSelection(column, isChecked) {
    const app = window.jsonlComparisonApp;
    if (app) {
        if (isChecked) {
            app.selectedColumns.add(column);
        } else {
            app.selectedColumns.delete(column);
        }
        // Don't refresh the table immediately to prevent panel from closing
        // The table will be refreshed when the panel is closed or when apply is clicked
    }
}

function applyColumnSelection() {
    const app = window.jsonlComparisonApp;
    if (app) {
        // Refresh the table with the new column selection
        app.displayComparison();
    }
}

function selectAllColumns() {
    const checkboxes = document.querySelectorAll('#columnSelector input[type="checkbox"]');
    const app = window.jsonlComparisonApp;
    if (app) {
        checkboxes.forEach(cb => {
            cb.checked = true;
            app.selectedColumns.add(cb.value);
        });
        // Don't refresh immediately - wait for apply
    }
}

function deselectAllColumns() {
    const checkboxes = document.querySelectorAll('#columnSelector input[type="checkbox"]');
    const app = window.jsonlComparisonApp;
    if (app) {
        checkboxes.forEach(cb => {
            cb.checked = false;
            app.selectedColumns.delete(cb.value);
        });
        // Keep at least sample_id column
        app.selectedColumns.add('sample_id');
        document.querySelector('input[value="sample_id"]').checked = true;
        // Don't refresh immediately - wait for apply
    }
}

function resetColumns() {
    const app = window.jsonlComparisonApp;
    if (app) {
        // Reset to default columns
        app.selectedColumns.clear();
        const defaultColumns = [
            'sample_id', 'named_entity', 'ground_truth', 'predicted',
            'wer', 'ne_word_wer', 'ne_char_er', 'exact_match', 'matched_span'
        ];
        defaultColumns.forEach(col => app.selectedColumns.add(col));
        
        // Update checkboxes
        const checkboxes = document.querySelectorAll('#columnSelector input[type="checkbox"]');
        checkboxes.forEach(cb => {
            cb.checked = defaultColumns.includes(cb.value);
        });
        
        // Don't refresh immediately - wait for apply
    }
}

function applyDownloadFilter() {
    const app = window.jsonlComparisonApp;
    if (!app) return;
    
    // Get filter values
    const werMin = document.getElementById('werMin') ? parseFloat(document.getElementById('werMin').value) || null : null;
    const werMax = document.getElementById('werMax') ? parseFloat(document.getElementById('werMax').value) || null : null;
    const neWerMin = document.getElementById('neWerMin') ? parseFloat(document.getElementById('neWerMin').value) || null : null;
    const neWerMax = document.getElementById('neWerMax') ? parseFloat(document.getElementById('neWerMax').value) || null : null;
    const neCerMin = document.getElementById('neCerMin') ? parseFloat(document.getElementById('neCerMin').value) || null : null;
    const neCerMax = document.getElementById('neCerMax') ? parseFloat(document.getElementById('neCerMax').value) || null : null;
    const matchedEntitiesFilter = document.getElementById('matchedEntitiesFilter') ? document.getElementById('matchedEntitiesFilter').value : 'all';
    const onlyWithAudio = document.getElementById('onlyWithAudio') ? document.getElementById('onlyWithAudio').checked : false;
    const onlyWithNamedEntity = document.getElementById('onlyWithNamedEntity') ? document.getElementById('onlyWithNamedEntity').checked : false;
    
    // Apply filters to table rows
    const rows = document.querySelectorAll('#comparisonTable tbody tr');
    const searchInput = document.getElementById('searchInput');
    const filterSelect = document.getElementById('filterExactMatch');
    const searchTerm = searchInput ? searchInput.value.toLowerCase() : '';
    const filter = filterSelect ? filterSelect.value : 'all';
    
    rows.forEach(row => {
        const sampleId = row.querySelector('.sample-id-text')?.textContent || '';
        const namedEntityCell = row.querySelector('.named-entity-cell');
        const matchedSpanCell = row.querySelector('td:nth-child(9)'); // Matched span column
        const werCell = row.querySelector('td:nth-child(5)'); // WER column
        const neWerCell = row.querySelector('td:nth-child(6)'); // NE Word WER column
        const neCerCell = row.querySelector('td:nth-child(7)'); // NE Char Error column
        const audioBtn = row.querySelector('.play-audio-btn');
        
        // Extract values from cells
        const namedEntityText = namedEntityCell?.textContent || '';
        const matchedSpanText = matchedSpanCell?.textContent || '';
        const werText = werCell?.textContent || '';
        const neWerText = neWerCell?.textContent || '';
        const neCerText = neCerCell?.textContent || '';
        
        // Parse numeric values
        const wer1 = parseFloat(werText.split('/')[0]) || null;
        const wer2 = parseFloat(werText.split('/')[1]) || null;
        const neWer1 = parseFloat(neWerText.split('/')[0]) || null;
        const neWer2 = parseFloat(neWerText.split('/')[1]) || null;
        const neCer1 = parseFloat(neCerText.split('/')[0]) || null;
        const neCer2 = parseFloat(neCerText.split('/')[1]) || null;
        
        // Apply filters
        let matchesFilter = true;
        
        // WER range filter
        if (werMin !== null || werMax !== null) {
            if (wer1 !== null) {
                if (werMin !== null && wer1 < werMin) matchesFilter = false;
                if (werMax !== null && wer1 > werMax) matchesFilter = false;
            }
            if (wer2 !== null) {
                if (werMin !== null && wer2 < werMin) matchesFilter = false;
                if (werMax !== null && wer2 > werMax) matchesFilter = false;
            }
        }
        
        // NE Word WER range filter
        if (neWerMin !== null || neWerMax !== null) {
            if (neWer1 !== null) {
                if (neWerMin !== null && neWer1 < neWerMin) matchesFilter = false;
                if (neWerMax !== null && neWer1 > neWerMax) matchesFilter = false;
            }
            if (neWer2 !== null) {
                if (neWerMin !== null && neWer2 < neWerMin) matchesFilter = false;
                if (neWerMax !== null && neWer2 > neWerMax) matchesFilter = false;
            }
        }
        
        // NE Char Error range filter
        if (neCerMin !== null || neCerMax !== null) {
            if (neCer1 !== null) {
                if (neCerMin !== null && neCer1 < neCerMin) matchesFilter = false;
                if (neCerMax !== null && neCer1 > neCerMax) matchesFilter = false;
            }
            if (neCer2 !== null) {
                if (neCerMin !== null && neCer2 < neCerMin) matchesFilter = false;
                if (neCerMax !== null && neCer2 > neCerMax) matchesFilter = false;
            }
        }
        
        // Matched entities filter
        if (matchedEntitiesFilter !== 'all') {
            const hasMatchedSpan = matchedSpanText.trim() !== '' && matchedSpanText !== 'N/A';
            if (matchedEntitiesFilter === 'matched' && !hasMatchedSpan) {
                matchesFilter = false;
            } else if (matchedEntitiesFilter === 'unmatched' && hasMatchedSpan) {
                matchesFilter = false;
            }
        }
        
        // Audio filter
        if (onlyWithAudio && !audioBtn) {
            matchesFilter = false;
        }
        
        // Named entity filter
        if (onlyWithNamedEntity && namedEntityText.trim() === '') {
            matchesFilter = false;
        }
        
        // Apply existing search and exact match filters
        const isExact = row.dataset.exactMatch === 'true';
        const isMismatch = row.dataset.mismatch === 'true';
        const text = row.textContent.toLowerCase();
        const matchesSearch = !searchTerm || text.includes(searchTerm);
        
        let matchesExactFilter = true;
        if (filter === 'exact') matchesExactFilter = isExact && !isMismatch;
        if (filter === 'mismatch') matchesExactFilter = isMismatch;
        
        // Final decision
        row.style.display = (matchesFilter && matchesSearch && matchesExactFilter) ? '' : 'none';
    });
    
    // Update results count
    const visibleRows = document.querySelectorAll('#comparisonTable tbody tr:not([style*="display: none"])');
    const resultsCount = document.getElementById('resultsCount');
    if (resultsCount) {
        resultsCount.textContent = `${visibleRows.length} samples`;
    }
    
    // Close the filter panel
    toggleDownloadFilter();
}

function resetDownloadFilter() {
    document.getElementById('werMin').value = '';
    document.getElementById('werMax').value = '';
    document.getElementById('neWerMin').value = '';
    document.getElementById('neWerMax').value = '';
    document.getElementById('neCerMin').value = '';
    document.getElementById('neCerMax').value = '';
    document.getElementById('matchedEntitiesFilter').value = 'all';
    document.getElementById('sampleLimit').value = '';
    document.getElementById('onlyWithAudio').checked = false;
    document.getElementById('onlyWithNamedEntity').checked = false;
}

function clearDownloadFilter() {
    resetDownloadFilter();
    toggleDownloadFilter();
}

function downloadFilteredData() {
    console.log('Download function called');
    const app = window.jsonlComparisonApp;
    if (!app) {
        console.error('App not found');
        return;
    }
    
    console.log('Getting filtered data...');
    const filteredData = app.getFilteredData();
    console.log('Filtered data:', filteredData);
    
    if (filteredData.length === 0) {
        alert('No data to download. Please adjust your filters.');
        return;
    }
    
    console.log('Converting to JSONL...');
    // Convert to JSONL format
    const jsonlContent = filteredData.map(entry => JSON.stringify(entry)).join('\n');
    console.log('JSONL content length:', jsonlContent.length);
    
    console.log('Creating download...');
    // Create download link
    const blob = new Blob([jsonlContent], { type: 'application/jsonl' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `filtered_data_${new Date().toISOString().slice(0, 10)}.jsonl`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    console.log('Download completed');
}

// Initialize the app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    const app = new JSONLComparisonTool();
    // Store app reference globally for access in global functions
    window.jsonlComparisonApp = app;
    
    document.addEventListener('click', (e) => {
        const btn = e.target.closest('.play-audio-btn');
        const audioLink = e.target.closest('.audio-link');
        
        // Handle play-audio-btn button
        if (btn) {
            e.preventDefault();
            e.stopPropagation();
            
            app.stopAudio();
            
            const audioPath = btn.getAttribute('data-audio-path');
            if (audioPath) {
                const audio = new Audio(audioPath);
                app.currentAudio = audio;
                
                audio.play().catch(error => {
                    console.error('Error playing audio:', error);
                });
                
                btn.classList.add('playing');
                audio.onended = () => btn.classList.remove('playing');
                audio.onerror = () => btn.classList.remove('playing');
            }
        }
        
        // Handle audio-link click
        if (audioLink) {
            e.preventDefault();
            e.stopPropagation();
            
            app.stopAudio();
            
            const audioPath = audioLink.getAttribute('data-audio-path');
            if (audioPath) {
                const audio = new Audio(audioPath);
                app.currentAudio = audio;
                
                audio.play().catch(error => {
                    console.error('Error playing audio:', error);
                });
                
                audioLink.classList.add('playing');
                audio.onended = () => audioLink.classList.remove('playing');
                audio.onerror = () => audioLink.classList.remove('playing');
            }
        }
    });
});