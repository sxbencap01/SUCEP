$ErrorActionPreference = "Stop"

$OutDir = Split-Path -Parent $MyInvocation.MyCommand.Path

function Add-Box {
    param($Page, [double]$X, [double]$Y, [double]$W, [double]$H, [string]$Text, [string]$Fill)
    $shape = $Page.DrawRectangle($X - $W / 2.0, $Y - $H / 2.0, $X + $W / 2.0, $Y + $H / 2.0)
    $shape.Text = $Text
    $shape.CellsU("FillForegnd").FormulaU = $Fill
    $shape.CellsU("LineColor").FormulaU = "RGB(45,45,45)"
    $shape.CellsU("LineWeight").FormulaU = "0.9 pt"
    $shape.CellsU("Char.Size").FormulaU = "9 pt"
    $shape.CellsU("Para.HorzAlign").FormulaU = "1"
    return $shape
}

function Add-Arrow {
    param($Page, [double]$X1, [double]$Y1, [double]$X2, [double]$Y2, [string]$Text = "")
    $line = $Page.DrawLine($X1, $Y1, $X2, $Y2)
    $line.CellsU("LineColor").FormulaU = "RGB(45,45,45)"
    $line.CellsU("LineWeight").FormulaU = "0.9 pt"
    $line.CellsU("EndArrow").FormulaU = "13"
    if ($Text.Length -gt 0) {
        $line.Text = $Text
        $line.CellsU("Char.Size").FormulaU = "7 pt"
    }
    return $line
}

function New-BlankVisioDoc {
    param($Visio, [string]$Title)
    $doc = $Visio.Documents.Add("")
    $page = $Visio.ActivePage
    $page.Name = $Title
    $page.PageSheet.CellsU("PageWidth").FormulaU = "11 in"
    $page.PageSheet.CellsU("PageHeight").FormulaU = "6.2 in"
    return @($doc, $page)
}

$visio = New-Object -ComObject Visio.Application
$visio.Visible = $false
$visio.AlertResponse = 7

try {
    # Fig. 1 source: unified SUCEP principle.
    $docPage = New-BlankVisioDoc $visio "Fig1_SUCEP_unified_principle"
    $doc = $docPage[0]
    $page = $docPage[1]
    $nodes = @(
        @("PCB graph`nGx", 1.15, "RGB(224,240,240)"),
        @("Relational representation`nzx = Phi(Gx)", 3.15, "RGB(119,215,209)"),
        @("Constrained energy`nEtheta(Gx,r)", 5.35, "RGB(221,232,246)"),
        @("Equilibrium solver`nr*", 7.35, "RGB(240,192,204)"),
        @("Conservative boundary`nGamma alpha", 9.35, "RGB(243,211,122)")
    )
    foreach ($n in $nodes) {
        Add-Box $page $n[1] 3.65 1.55 0.72 $n[0] $n[2] | Out-Null
    }
    for ($i = 0; $i -lt $nodes.Count - 1; $i++) {
        Add-Arrow $page ($nodes[$i][1] + 0.78) 3.65 ($nodes[$i + 1][1] - 0.78) 3.65 | Out-Null
    }
    Add-Box $page 5.25 1.85 8.6 0.62 "Graph descriptors, physics constraints, perturbation audits, stability envelopes and calibration are represented as projections of one constrained energy landscape." "RGB(255,255,255)" | Out-Null
    $doc.SaveAs((Join-Path $OutDir "Fig1_SUCEP_unified_principle.vsdx"))
    $doc.Close()

    # Fig. 2 source: structured energy architecture.
    $docPage = New-BlankVisioDoc $visio "Fig2_SUCEP_energy_architecture"
    $doc = $docPage[0]
    $page = $docPage[1]
    Add-Box $page 1.45 4.45 1.65 0.62 "Job features`nx" "RGB(221,232,246)" | Out-Null
    Add-Box $page 1.45 3.15 1.65 0.62 "Graph descriptors`ng" "RGB(224,240,240)" | Out-Null
    Add-Box $page 3.55 3.80 1.80 0.72 "Representation map`nzx" "RGB(119,215,209)" | Out-Null
    Add-Box $page 5.75 4.45 1.80 0.62 "Process setting`nr" "RGB(255,255,255)" | Out-Null
    Add-Box $page 5.75 3.15 1.80 0.62 "Physics descriptor`nrho(x,r)" "RGB(255,255,255)" | Out-Null
    Add-Box $page 7.85 4.45 1.70 0.62 "Free branch" "RGB(221,232,246)" | Out-Null
    Add-Box $page 7.85 3.15 1.70 0.62 "Monotonic branch" "RGB(224,240,240)" | Out-Null
    Add-Box $page 9.75 3.80 1.55 0.78 "Bounded energy`nEtheta" "RGB(240,192,204)" | Out-Null
    Add-Arrow $page 2.28 4.45 2.65 4.02 | Out-Null
    Add-Arrow $page 2.28 3.15 2.65 3.58 | Out-Null
    Add-Arrow $page 4.45 3.80 4.85 4.25 | Out-Null
    Add-Arrow $page 6.65 4.45 7.00 4.45 | Out-Null
    Add-Arrow $page 6.65 3.15 7.00 3.15 | Out-Null
    Add-Arrow $page 8.70 4.45 9.05 4.05 | Out-Null
    Add-Arrow $page 8.70 3.15 9.05 3.55 | Out-Null
    $doc.SaveAs((Join-Path $OutDir "Fig2_SUCEP_energy_architecture.vsdx"))
    $doc.Close()

    # Workflow source: validation and evidence chain.
    $docPage = New-BlankVisioDoc $visio "SUCEP_validation_workflow"
    $doc = $docPage[0]
    $page = $docPage[1]
    $steps = @(
        @("Train SUCEP`nrandom train split", 1.30, 4.20, "RGB(221,232,246)"),
        @("Calibration jobs`nestimate q", 3.30, 4.20, "RGB(243,211,122)"),
        @("Final test jobs`nbenchmark", 5.30, 4.20, "RGB(240,192,204)"),
        @("Mechanism ablation`nretrain variants", 7.30, 4.20, "RGB(224,240,240)"),
        @("Holdout probes`nfamily and template", 9.30, 4.20, "RGB(119,215,209)")
    )
    foreach ($s in $steps) {
        Add-Box $page $s[1] $s[2] 1.55 0.72 $s[0] $s[3] | Out-Null
    }
    for ($i = 0; $i -lt $steps.Count - 1; $i++) {
        Add-Arrow $page ($steps[$i][1] + 0.78) 4.20 ($steps[$i + 1][1] - 0.78) 4.20 | Out-Null
    }
    Add-Box $page 5.35 2.25 8.8 0.62 "All results are exported as tables, source data and publication figures. The split-conformal boundary uses held-out calibration jobs and a separate final test set." "RGB(255,255,255)" | Out-Null
    $doc.SaveAs((Join-Path $OutDir "SUCEP_validation_workflow.vsdx"))
    $doc.Close()
}
finally {
    $visio.Quit()
}

Write-Output "Created SUCEP Visio source files in $OutDir"
