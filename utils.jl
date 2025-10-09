import Pkg; using Pkg
using Random
using Flux.Losses;
using Flux;
using Plots

function buildClassANN(numInputs::Int, topology::AbstractArray{<:Int,1}, numOutputs::Int;
                    transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology))) 
    ann=Chain();
    numInputsLayer = numInputs;
    for numHiddenLayer in 1:length(topology)
        numNeurons = topology[numHiddenLayer];
        ann = Chain(ann..., Dense(numInputsLayer, numNeurons, transferFunctions[numHiddenLayer]));
        numInputsLayer = numNeurons;
    end;
    if (numOutputs == 1)
        ann = Chain(ann..., Dense(numInputsLayer, 1, σ));
    else
        ann = Chain(ann..., Dense(numInputsLayer, numOutputs, identity));
        ann = Chain(ann..., softmax);
    end;
    return ann;
end;    

function calculateMinMaxNormalizationParameters(dataset::AbstractArray{<:Real,2})
    return minimum(dataset, dims=1), maximum(dataset, dims=1)
end;


function oneHotEncoding(feature::AbstractArray{<:Any,1},      
        classes::AbstractArray{<:Any,1})
    @assert(all([in(value, classes) for value in feature]));
    
    numClasses = length(classes);
    @assert(numClasses>1)
    
    if (numClasses==2)
        oneHot = reshape(feature.==classes[1], :, 1);
    else
        oneHot =  BitArray{2}(undef, length(feature), numClasses);
        for numClass = 1:numClasses
            oneHot[:,numClass] .= (feature.==classes[numClass]);
        end;
    end;
    return oneHot;
end;

oneHotEncoding(feature::AbstractArray{<:Any,1}) = begin
    classes = unique(feature)
    return oneHotEncoding(feature, classes)
end

function normalizeMinMax!(dataset::AbstractArray{<:Real,2},      
        normalizationParameters::NTuple{2, AbstractArray{<:Real,2}})
   minValues = normalizationParameters[1];
    maxValues = normalizationParameters[2];
    dataset .-= minValues;
    dataset ./= (maxValues .- minValues);
    dataset[:, vec(minValues.==maxValues)] .= 0;
    return dataset;
end;


function plot_losses(plot::Plots.Plot{Plots.GRBackend}, train_losses, validation_losses, test_losses, best_epoch; title="Loss Evolution", label="")
    plot!(plot, train_losses, label="$(label) Train", lw=2, color=:blue)
    
    if !isempty(validation_losses)
        plot!(plot, validation_losses, label="$(label) Val", lw=2, color=:orange)
    end
    
    if !isempty(test_losses)
        plot!(plot, test_losses, label="$(label) Test", lw=2, color=:green)
    end

    if best_epoch > 0
        vline!(plot, [best_epoch], lw=1.5, linestyle=:dashdot, label="")
        best_epoch_index = best_epoch + 1
        best_y = validation_losses[best_epoch_index]
        scatter!(plot, [best_epoch], [best_y]; markersize=6, marker=:star5, label="best val")
        annotate!(plot, best_epoch, best_y, text(" best epoch $best_epoch\nval=$(round(best_y, sigdigits=5))", :bottom, 8))
    end
    xlabel!("Epochs")
    ylabel!("Loss")
    title!(title)
    return plot
end